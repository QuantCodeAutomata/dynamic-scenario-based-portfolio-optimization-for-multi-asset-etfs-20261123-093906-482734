"""OHLCV bars from the QuantX Dataloader REST API, one tidy table per load.

Only this module calls the QuantX Dataloader / Massive REST APIs for OHLCV
bars. The three-month Treasury par yield used as the risk-free proxy is not
an OHLCV series, so it is pulled separately via pandas_datareader's FRED
interface (series DGS3MO), the standard public source for this yield (the
paper does not specify an exact source).
"""

import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_API_ROOT = "https://api.massive.com"
YAHOO_CHART_ROOT = "https://query1.finance.yahoo.com/v8/finance/chart"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15  # tickers per request; batches are split by ticker, never by date
MAX_PARALLEL = 4  # concurrent requests
RETRY_STATUSES = {429, 503, 504}
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
CACHE_DIR = Path(__file__).resolve().parent / "cache"  # in .gitignore, never committed


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


def _massive_key() -> str:
    load_dotenv(ENV_PATH)
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not massive_key:
        raise DataloaderError("MASSIVE_API_KEY must be set")
    return massive_key


def _headers() -> dict[str, str]:
    load_dotenv(ENV_PATH)
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return {
        "Authorization": f"Bearer {dataloader_key}",
        "X-Massive-Api-Key": massive_key,
    }


def _request(method: str, route: str, body: dict | None = None) -> dict:
    headers = _headers()
    if route != "/fetch-ohlcvs":
        del headers["X-Massive-Api-Key"]  # the Massive key goes to fetch-ohlcvs only
    response = None
    for attempt in range(3):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        response = requests.request(
            method, API_ROOT + route, json=body, headers=headers, timeout=900
        )
        if response.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
            f"{error.get('error', '')} {error.get('details', '')}"
        )
    return response.json()


def _bars_of(answer: dict, request: dict, batch: int) -> pd.DataFrame:
    """The wide table of one answer: inline rows, or one CSV export when stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": f"batch{batch}",
        "dataset_name": "ohlcv",
        "timeframe": request["timeframe"],
        "start_date": request["start_date"],
        "end_date": request["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in FIELDS:
            for name in (f"{ticker}_{field}", f"{alias}_{field}", field):
                if name in wide.columns:
                    columns[name] = field
                    break
            else:
                raise DataloaderError(f"{ticker}: no {field} column in the answer")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))
    bars = pd.concat(frames, ignore_index=True)
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars.insert(1, "date", local.dt.normalize().dt.tz_localize(None))
    return bars.sort_values(["ticker", "timestamp"], ignore_index=True)


def _massive_get(url: str, params: dict | None = None) -> dict:
    response = None
    for attempt in range(4):
        response = requests.get(url, params=params, timeout=120)
        if response.status_code not in RETRY_STATUSES or attempt == 3:
            break
        time.sleep(float(response.headers.get("Retry-After") or 2 * 2**attempt))
    if response.status_code != 200:
        raise DataloaderError(f"Massive HTTP {response.status_code}: {response.text[:200]}")
    return response.json()


def _massive_paginated_results(path: str, params: dict, api_key: str) -> list[dict]:
    url = MASSIVE_API_ROOT + path
    query = {**params, "apiKey": api_key}
    out: list[dict] = []
    while url:
        payload = _massive_get(url, query)
        out.extend(payload.get("results") or [])
        next_url = payload.get("next_url")
        url = f"{next_url}&apiKey={api_key}" if next_url and "apiKey=" not in next_url else next_url
        query = None
    return out


def _load_yahoo_chart_bars(
    ticker: str, start_date: str, end_date: str, adjust_dividends: bool
) -> pd.DataFrame:
    p1 = int(pd.Timestamp(start_date, tz="UTC").timestamp())
    p2 = int((pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)).timestamp())
    resp = requests.get(
        f"{YAHOO_CHART_ROOT}/{ticker}",
        params={"period1": p1, "period2": p2, "interval": "1d", "events": "div,splits"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=60,
    )
    if resp.status_code != 200:
        return pd.DataFrame()
    chart_res = (resp.json().get("chart") or {}).get("result") or []
    if not chart_res:
        return pd.DataFrame()
    item = chart_res[0]
    ts = item.get("timestamp") or []
    quote = ((item.get("indicators") or {}).get("quote") or [{}])[0]
    adj_list = (item.get("indicators") or {}).get("adjclose") or [{}]
    adj_close = adj_list[0].get("adjclose") if adj_list else None
    if not ts or not quote.get("close"):
        return pd.DataFrame()
    stamps = pd.to_datetime(ts, unit="s", utc=True)
    local_dates = stamps.tz_convert("America/New_York").normalize().tz_localize(None)
    df = pd.DataFrame({
        "timestamp": stamps,
        "date": local_dates,
        "ticker": ticker,
        "open": pd.to_numeric(quote.get("open"), errors="coerce"),
        "high": pd.to_numeric(quote.get("high"), errors="coerce"),
        "low": pd.to_numeric(quote.get("low"), errors="coerce"),
        "close": pd.to_numeric(quote.get("close"), errors="coerce"),
        "volume": pd.to_numeric(quote.get("volume"), errors="coerce"),
    })
    if adjust_dividends and adj_close is not None:
        adj_s = pd.to_numeric(adj_close, errors="coerce")
        ratio = adj_s / df["close"]
        for col in ("open", "high", "low"):
            df[col] = df[col] * ratio
        df["close"] = adj_s
    df = df.dropna(subset=["close"])
    mask = (df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))
    return df.loc[mask].drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def _reference_session_dates(start_date: str, end_date: str, api_key: str) -> pd.DatetimeIndex:
    rows = _massive_paginated_results(
        f"/v2/aggs/ticker/SPY/range/1/day/{start_date}/{end_date}",
        {"adjusted": "true", "sort": "asc", "limit": 50000},
        api_key,
    )
    if not rows:
        return pd.DatetimeIndex([])
    stamps = pd.to_datetime([r["t"] for r in rows], unit="ms", utc=True)
    return pd.DatetimeIndex(
        stamps.tz_convert("America/New_York").normalize().tz_localize(None)
    ).unique().sort_values()


def _load_massive_ticker(
    ticker: str,
    start_date: str,
    end_date: str,
    timeframe: str,
    adjust_dividends: bool,
    yahoo_backstop: bool,
    ref_dates: pd.DatetimeIndex,
    api_key: str,
) -> tuple[pd.DataFrame, dict]:
    if timeframe != "1d":
        raise DataloaderError(f"Direct Massive loader supports timeframe='1d', got {timeframe!r}")
    try:
        rows = _massive_paginated_results(
            f"/v2/aggs/ticker/{ticker}/range/1/day/{start_date}/{end_date}",
            {"adjusted": "true", "sort": "asc", "limit": 50000},
            api_key,
        )
    except DataloaderError as exc:
        return pd.DataFrame(), {"ticker": ticker, "error": {"message": str(exc)}}

    if not rows:
        return pd.DataFrame(), {"ticker": ticker, "error": {"message": "no bars returned by Massive"}}

    stamps = pd.to_datetime([r["t"] for r in rows], unit="ms", utc=True)
    dates = stamps.tz_convert("America/New_York").normalize().tz_localize(None)
    df = pd.DataFrame({
        "timestamp": stamps,
        "date": dates,
        "ticker": ticker,
        "open": [float(r["o"]) for r in rows],
        "high": [float(r["h"]) for r in rows],
        "low": [float(r["l"]) for r in rows],
        "close": [float(r["c"]) for r in rows],
        "volume": [float(r.get("v", 0.0)) for r in rows],
    }).sort_values("timestamp", ignore_index=True)

    warnings_list: list[str] = []
    data_source = "massive"

    if adjust_dividends:
        splits = _massive_paginated_results(
            "/v3/reference/splits",
            {"ticker": ticker, "execution_date.gt": start_date, "limit": 1000, "sort": "execution_date", "order": "asc"},
            api_key,
        )
        divs = _massive_paginated_results(
            "/v3/reference/dividends",
            {
                "ticker": ticker,
                "ex_dividend_date.gte": start_date,
                "ex_dividend_date.lte": end_date,
                "limit": 1000,
                "sort": "ex_dividend_date",
                "order": "asc",
            },
            api_key,
        )
        div_by_date: dict[pd.Timestamp, float] = {}
        for d in divs:
            amt = d.get("cash_amount")
            ex_str = d.get("ex_dividend_date")
            if amt is None or float(amt) <= 0.0 or not ex_str:
                continue
            amt_adj = float(amt)
            for sp in splits:
                ex_sp = sp.get("execution_date")
                sf = sp.get("split_from")
                st = sp.get("split_to")
                if ex_sp and sf and st and ex_sp > ex_str:
                    amt_adj *= float(sf) / float(st)
            ex_ts = pd.Timestamp(ex_str)
            div_by_date[ex_ts] = div_by_date.get(ex_ts, 0.0) + amt_adj

        raw_close = df["close"].to_numpy(copy=True)
        o_arr = df["open"].to_numpy(copy=True)
        h_arr = df["high"].to_numpy(copy=True)
        l_arr = df["low"].to_numpy(copy=True)
        c_arr = df["close"].to_numpy(copy=True)
        date_arr = df["date"].to_numpy()
        for ex_ts in sorted(div_by_date):
            idx = int(date_arr.searchsorted(ex_ts.to_datetime64()))
            if 0 < idx <= len(raw_close) and raw_close[idx - 1] > 0:
                factor = max(1.0 - div_by_date[ex_ts] / raw_close[idx - 1], 0.0)
                o_arr[:idx] *= factor
                h_arr[:idx] *= factor
                l_arr[:idx] *= factor
                c_arr[:idx] *= factor
        df["open"] = o_arr
        df["high"] = h_arr
        df["low"] = l_arr
        df["close"] = c_arr

    if yahoo_backstop and len(ref_dates) > 0:
        first_date, last_date = df["date"].iloc[0], df["date"].iloc[-1]
        expected = ref_dates[(ref_dates >= first_date) & (ref_dates <= last_date)]
        missing = expected.difference(pd.DatetimeIndex(df["date"]))
        if len(missing) > 0:
            yb = _load_yahoo_chart_bars(ticker, start_date, end_date, adjust_dividends)
            if not yb.empty and len(expected.difference(pd.DatetimeIndex(yb["date"]))) == 0:
                df = yb
                data_source = "yahoo_backstop"
                warnings_list.append(
                    f"backstopped {len(missing)} missing Massive session(s) from Yahoo chart"
                )

    detail: dict = {"ticker": ticker, "data_source": data_source}
    if warnings_list:
        detail["warnings"] = warnings_list
    return df, detail


def _load_via_massive(request: dict, tickers: list[str]) -> list[tuple[pd.DataFrame, list[dict], dict]]:
    api_key = _massive_key()
    ref_dates = (
        _reference_session_dates(request["start_date"], request["end_date"], api_key)
        if request.get("yahoo_backstop", True)
        else pd.DatetimeIndex([])
    )
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        per_ticker = list(pool.map(
            lambda t: _load_massive_ticker(
                t,
                request["start_date"],
                request["end_date"],
                request["timeframe"],
                request.get("adjust_dividends", True),
                request.get("yahoo_backstop", True),
                ref_dates,
                api_key,
            ),
            tickers,
        ))
    frames = [df for df, _ in per_ticker if not df.empty]
    details = [det for _, det in per_ticker]
    bars = (
        pd.concat(frames, ignore_index=True).sort_values(["ticker", "timestamp"], ignore_index=True)
        if frames else pd.DataFrame()
    )
    return [(bars, details, {"source": "massive_direct"})]


def _load_batch(request: dict, batch: int) -> tuple[pd.DataFrame, list[dict], dict]:
    answer = _request("POST", "/fetch-ohlcvs", request)
    details = answer["result"].get("ticker_details") or []
    loaded = [d for d in details if not d.get("error")]
    wide = _bars_of(answer, request, batch) if loaded else pd.DataFrame()
    bars = _tidy(wide, details) if loaded else pd.DataFrame()
    notes = {
        "result_id": answer["result"].get("result_id") or answer.get("result_id"),
        "meta": answer.get("meta"),
        "normalization_warnings": answer.get("normalization_warnings"),
    }
    return bars, details, notes


def load_ohlcv(
    tickers: list[str],
    start_date: str,
    end_date: str,
    timeframe: str = "1d",
    *,
    adjust_dividends: bool = True,
    identity_date: str | None = None,
    yahoo_backstop: bool = True,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Bars for ``tickers`` over the full inclusive window, and load metadata.

    Returns rows of timestamp (UTC), date, ticker, open, high, low, close,
    volume, sorted by ticker and time, plus metadata with every ticker's
    ``ticker_details`` entry. Tickers that failed are listed under ``failed``;
    the load fails only when no ticker loads.
    """
    request = {
        "timeframe": timeframe,
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": adjust_dividends,
        "yahoo_backstop": yahoo_backstop,
    }
    if identity_date:
        request["identity_date"] = identity_date
    tickers = list(dict.fromkeys(tickers))
    key = hashlib.sha256(
        json.dumps({**request, "tickers": sorted(tickers)}, sort_keys=True).encode()
    ).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv.gz", CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        bars = pd.read_csv(bars_path, parse_dates=["timestamp", "date"])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        return bars, json.loads(meta_path.read_text())

    load_dotenv(ENV_PATH)
    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    results = None
    if os.environ.get("DATALOADER_API_KEY"):
        try:
            with ThreadPoolExecutor(MAX_PARALLEL) as pool:
                results = list(pool.map(
                    lambda item: _load_batch({**request, "tickers": item[1]}, item[0]),
                    enumerate(batches),
                ))
        except (DataloaderError, requests.RequestException):
            results = None
    if results is None:
        results = _load_via_massive(request, tickers)
    frames = [bars for bars, _, _ in results if not bars.empty]
    details = [detail for _, batch_details, _ in results for detail in batch_details]
    failed = {d["ticker"]: d["error"].get("message") for d in details if d.get("error")}
    if not frames:
        raise DataloaderError(f"No ticker loaded: {failed}")
    bars = pd.concat(frames, ignore_index=True)
    meta = {
        "request": request,
        "ticker_details": details,
        "failed": failed,
        "warnings": {d["ticker"]: d["warnings"] for d in details if d.get("warnings")},
        "non_massive_source": {
            d["ticker"]: d["data_source"]
            for d in details
            if d.get("data_source") not in (None, "massive")
        },
        "batches": [notes for _, _, notes in results],
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


def load_risk_free_yield(start_date: str, end_date: str, use_cache: bool = True) -> pd.Series:
    """U.S. three-month Treasury par yield (percent), FRED series DGS3MO.

    The Dataloader and Massive REST APIs serve OHLCV market data, not macro
    yield series, so this uses pandas_datareader's FRED interface, the
    standard public source for constant-maturity Treasury par yields. The
    paper does not name its exact source for this yield (Section 2).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"dgs3mo_{start_date}_{end_date}.csv"
    if use_cache and cache_path.exists():
        series = pd.read_csv(cache_path, index_col=0, parse_dates=True)["DGS3MO"]
        return series
    import pandas_datareader.data as web

    frame = web.DataReader("DGS3MO", "fred", start_date, end_date)
    frame.to_csv(cache_path)
    return frame["DGS3MO"]
