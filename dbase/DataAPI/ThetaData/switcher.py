"""ThetaData API per-call version switcher with dynamic v2/v3 failover.

Routes ThetaData API calls to V2 or V3 at call time based on the
``THETADATA_USE_V3`` environment variable, and automatically fails over to
the healthy alternate terminal when the active terminal is disconnected or
unreachable.

Comment density: orchestration

Core Functions:
    get_theta_version: Return the active terminal version (``"v2"`` or ``"v3"``).
    set_theta_version: Update ``THETADATA_USE_V3`` in-process to ``"v2"`` or ``"v3"``.
    ping_proxy: Health-check active terminal and fail over if alternate is healthy.

Processing Flow:
    1. Evaluate ``_use_v2()`` from ``os.environ["THETADATA_USE_V3"]``.
    2. Execute the active terminal call (v2 or v3).
    3. On terminal-down errors (HTTP 474 disconnect, 571 server restart,
       502/503/504 gateway error, or connection/timeout failure) when
       ``THETADATA_AUTO_FAILOVER`` is enabled, probe the alternate terminal once.
    4. If the alternate terminal responds healthy (HTTP 200), flip
       ``THETADATA_USE_V3`` in-process and retry the call once.
    5. If both terminals are down, leave ``THETADATA_USE_V3`` unchanged,
       start one background path probe, and surface the original error.
"""

import os
import subprocess
import threading
from typing import Any, Callable, Optional, Tuple

import pandas as pd
import requests
from trade.helpers.Logging import setup_logger
from .proxy import set_use_proxy, set_should_schedule, get_proxy_url
from .utils import (
    resample,
    bootstrap_ohlc,
    convert_time_to_miliseconds,
    extract_numeric_value,
    identify_length,
    is_theta_data_retrieval_successful,
)
from dbase.utils import enforce_bus_hours, add_eod_timestamp
from ..ThetaExceptions import (
    ThetaDataDisconnected,
    ThetaDataNotFound,
    ThetaDataServerRestart,
    ThetaDataUnknownError,
    raise_thetadata_exception,
)
from .patches import ThetaDataPatchProcessor

logger = setup_logger("dbase.DataAPI.ThetaData.switcher", stream_log_level="WARNING")

_VALID_THETA_VERSIONS: Tuple[str, str] = ("v2", "v3")
_TERMINAL_DOWN_EXCEPTIONS: Tuple[type, ...] = (
    ThetaDataDisconnected,
    ThetaDataServerRestart,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
)
_GATEWAY_ERROR_MARKERS: Tuple[str, ...] = (
    "Status code: 502",
    "Status code: 503",
    "Status code: 504",
)
# ponytail: in-process lock guards concurrent failover probes; sufficient per bot process
_FAILOVER_LOCK = threading.Lock()
# ponytail: one flag per process. The other bot is gated by network_probe.sh
# --once-window. A restarted process can probe again after that window.
# Audit 2026-12-09 section 4.
_PATH_PROBE_STARTED = False
_PATH_PROBE_WARNED = False
_DEFAULT_PATH_PROBE = "/Users/macmini/dev/ops/scripts/network_probe.sh"


def _use_v2() -> bool:
    """Return True when ``THETADATA_USE_V3`` selects the V2 terminal."""
    return os.environ.get("THETADATA_USE_V3", "false").strip().lower() == "false"


def get_use_v2() -> bool:
    """Return True when the active ThetaData terminal is V2."""
    return _use_v2()


def get_theta_version() -> str:
    """Return the active ThetaData terminal version for this process.

    Returns:
        ``"v2"`` when ``THETADATA_USE_V3`` is false/unset, otherwise ``"v3"``.
    """
    return "v2" if _use_v2() else "v3"


def set_theta_version(version: str) -> str:
    """Switch the active ThetaData terminal version in-process.

    Updates ``os.environ["THETADATA_USE_V3"]`` immediately for all subsequent
    switcher calls in the current process.

    Args:
        version: Target terminal version, ``"v2"`` or ``"v3"`` (case-insensitive).

    Returns:
        Normalized version string (``"v2"`` or ``"v3"``).

    Raises:
        ValueError: If ``version`` is not ``"v2"`` or ``"v3"``.
    """
    normalized = str(version).strip().lower()
    if normalized not in _VALID_THETA_VERSIONS:
        raise ValueError(
            f"Invalid ThetaData version '{version}'; expected 'v2' or 'v3'."
        )
    os.environ["THETADATA_USE_V3"] = "false" if normalized == "v2" else "true"
    return normalized


def _auto_failover_enabled() -> bool:
    """Return True unless ``THETADATA_AUTO_FAILOVER`` explicitly disables failover."""
    return os.environ.get("THETADATA_AUTO_FAILOVER", "true").strip().lower() not in (
        "false",
        "0",
        "no",
        "off",
    )


def _is_terminal_down_error(exc: BaseException) -> bool:
    """Return True when an exception indicates the active terminal is down or unreachable.

    Ordinary data misses (472 ``ThetaDataNotFound``) and parameter errors (473)
    return False so only real terminal outages trigger failover.

    Args:
        exc: Exception raised by a v2 or v3 ThetaData call.

    Returns:
        True for 474 disconnect, 571 server restart, connection/timeout errors,
        or 502/503/504 gateway errors wrapped in ``ThetaDataUnknownError``.
    """
    if isinstance(exc, _TERMINAL_DOWN_EXCEPTIONS):
        return True
    if isinstance(exc, ThetaDataUnknownError):
        msg = str(exc)
        return any(marker in msg for marker in _GATEWAY_ERROR_MARKERS)
    return False


def _probe_terminal(use_v2: bool, *args: Any, **kwargs: Any) -> Any:
    """Run the V2 or V3 proxy health check.

    Args:
        use_v2: True to ping V2, False to ping V3.
        *args: Positional args forwarded to ``ping_proxy_v2`` / ``ping_proxy_v3``.
        **kwargs: Keyword args forwarded to ``ping_proxy_v2`` / ``ping_proxy_v3``.

    Returns:
        ``PingProxyResult`` from the probed terminal.
    """
    if use_v2:
        from .proxy import ping_proxy_v2

        return ping_proxy_v2(*args, **kwargs)
    from .proxy import ping_proxy_v3

    return ping_proxy_v3(*args, **kwargs)


def _spawn_path_probe() -> None:
    """Start one background path probe. Never raises and never waits.

    Empty ``THETADATA_NETWORK_PROBE`` disables the spawn. Unset uses the ops
    script. A missing script logs once and leaves the ping result unchanged.
    """
    global _PATH_PROBE_STARTED, _PATH_PROBE_WARNED
    if _PATH_PROBE_STARTED:
        return
    cmd = os.environ.get("THETADATA_NETWORK_PROBE", _DEFAULT_PATH_PROBE)
    if cmd == "":
        _PATH_PROBE_STARTED = True
        return
    if not os.path.isfile(cmd):
        if not _PATH_PROBE_WARNED:
            logger.warning("ThetaData path probe skipped: script missing at %s", cmd)
            _PATH_PROBE_WARNED = True
        return
    try:
        subprocess.Popen(
            [
                cmd,
                "--port",
                "443",
                "--control",
                "1.1.1.1",
                "--once-window",
                "900",
                "nexus-api.thetadata.us",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        if not _PATH_PROBE_WARNED:
            logger.warning("ThetaData path probe failed to start: %s", exc)
            _PATH_PROBE_WARNED = True
        return
    _PATH_PROBE_STARTED = True


def _try_failover(
    failed_use_v2: bool,
    reason: str,
    *probe_args: Any,
    **probe_kwargs: Any,
) -> Tuple[bool, Optional[Any]]:
    """Attempt to fail over to the alternate terminal after a terminal-down failure.

    Serializes failover probes under ``_FAILOVER_LOCK`` so concurrent threads do
    not stampede the alternate terminal or double-flip the toggle.

    Args:
        failed_use_v2: True if the failing call ran against V2, False if V3.
        reason: Short description of the failure that triggered failover.
        *probe_args: Optional positional args forwarded to the alternate ping.
        **probe_kwargs: Optional keyword args forwarded to the alternate ping.

    Returns:
        Tuple ``(switched, alternate_ping_result)``. ``switched`` is True when
        the process is now pointing at the alternate terminal (either flipped by
        this call or already flipped by another thread). ``alternate_ping_result``
        is the ``PingProxyResult`` when this call performed the probe, else None.
    """
    if not _auto_failover_enabled():
        return False, None

    failed_ver = "v2" if failed_use_v2 else "v3"
    alt_use_v2 = not failed_use_v2
    alt_ver = "v2" if alt_use_v2 else "v3"
    alt_res: Optional[Any] = None

    with _FAILOVER_LOCK:
        ## Another thread may already have flipped the active terminal while we waited
        if _use_v2() != failed_use_v2:
            return True, None

        alt_res = _probe_terminal(alt_use_v2, *probe_args, **probe_kwargs)
        alt_ok = bool(alt_res.ok) if hasattr(alt_res, "ok") else bool(alt_res)
        if alt_ok:
            set_theta_version(alt_ver)
            logger.warning(
                "ThetaData failover: %s failed (%s); %s probe healthy -> switched to %s",
                failed_ver,
                reason,
                alt_ver,
                alt_ver,
            )
            return True, alt_res

        alt_msg = alt_res.message() if hasattr(alt_res, "message") else str(alt_res)
        logger.warning(
            "ThetaData failover aborted: %s failed (%s) and %s probe also failed (%s); keeping %s",
            failed_ver,
            reason,
            alt_ver,
            alt_msg,
            failed_ver,
        )

    ## Outside the lock so a traceroute cannot stall the next failover.
    _spawn_path_probe()
    return False, alt_res


def _dispatch(
    func_name: str,
    v2_call: Callable[[], Any],
    v3_call: Callable[[], Any],
) -> Any:
    """Invoke the active v2/v3 implementation with single-shot failover on outage.

    Args:
        func_name: Public switcher function name for structured call logging.
        v2_call: Zero-argument callable executing the V2 implementation.
        v3_call: Zero-argument callable executing the V3 implementation.

    Returns:
        Raw result from the active (or failed-over) terminal implementation.
    """
    use_v2 = _use_v2()
    _log_call(func_name, use_v2)
    active_call = v2_call if use_v2 else v3_call
    alt_call = v3_call if use_v2 else v2_call
    try:
        return active_call()
    except Exception as exc:
        ## Only terminal-down failures (474/571/502/connection) may trigger failover
        if not _is_terminal_down_error(exc):
            raise
        switched, _ = _try_failover(use_v2, f"{func_name}: {type(exc).__name__}: {exc}")
        if not switched:
            raise
        _log_call(func_name, not use_v2)
        return alt_call()


def _log_call(func_name: str, use_v2: bool) -> None:
    version = "v2" if use_v2 else "v3"
    logger.info("Switcher call %s -> %s", func_name, version)


def _apply_patches(func_name: str, result, *args, **kwargs):
    return ThetaDataPatchProcessor.apply_patches(func_name, result, *args, **kwargs)


def _is_single_option_query(**params) -> bool:
    """Return True when the call is a fully specified single-contract window.

    Args:
        **params: Switcher retrieve kwargs.

    Returns:
        True when symbol, dates, exp, right, and strike are all set.
    """
    return not any(
        params.get(key) is None
        for key in ("symbol", "start_date", "end_date", "exp", "right", "strike")
    )


def _hist_endpoint_for_kind(kind: str) -> str:
    """Return the v2 or v3 hist path for EOD, OHLC, or quote coverage messages.

    Args:
        kind: ``eod``, ``ohlc``, or ``quote``.

    Returns:
        Full endpoint URL (no query string).
    """
    if _use_v2():
        return {
            "eod": "http://127.0.0.1:25510/v2/hist/option/eod",
            "ohlc": "http://127.0.0.1:25510/v2/hist/option/ohlc",
            "quote": "http://127.0.0.1:25510/v2/hist/option/quote",
        }[kind]
    from dbase.DataAPI.ThetaData.v3.vars import EOD_OHLC, HISTORICAL_QUOTE, OHLC_URL

    return {"eod": EOD_OHLC, "ohlc": OHLC_URL, "quote": HISTORICAL_QUOTE}[kind]


def _enforce_single_option_listed_coverage(res, *, kind: str, **params):
    """Apply listed-session omit/raise to single-option EOD/OHLC frames.

    Args:
        res: Vendor frame.
        kind: ``eod``, ``ohlc``, or ``quote`` (selects the hist endpoint in messages).
        **params: Same kwargs as retrieve_eod_ohlc / retrieve_ohlc.

    Returns:
        Coverage-clipped frame, or ``res`` unchanged for bulk/incomplete queries.
    """
    if not _is_single_option_query(**params) or not isinstance(res, pd.DataFrame):
        return res
    from dbase.DataAPI.ThetaData.v3.utils import enforce_listed_session_coverage

    return enforce_listed_session_coverage(
        res,
        start_date=params["start_date"],
        end_date=params["end_date"],
        symbol=params["symbol"],
        exp=params["exp"],
        right=params["right"],
        strike=params["strike"],
        endpoint=_hist_endpoint_for_kind(kind),
        interval=params.get("interval"),
    )


def retrieve_quote_rt(
    symbol: str = None,
    exp: str = None,
    right: str = None,
    strike: float = None,
    start_time: str = None,
    print_url: bool = False,
    end_time: str = None,
    ts: bool = False,
    proxy: str = None,
    start_date: str = None,
    end_date: str = None,
    *,
    opttick: str = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Retrieve realtime Quote snapshot for a symbol.

    Automatically handles ticker symbol changes (e.g., FB -> META).

    This is a snapshot query (current/realtime data), so it uses the current symbol.

    Parameters
    ----------
    symbol : str
        Underlying symbol (e.g., 'AAPL').
    exp : str
        Expiration date in 'YYYY-MM-DD' format.
    right : str
        Option right ('call' or 'put').
    strike : float
        Strike price of the option.
    start_time : str
        Start time for intraday data (for backward compatibility, unused in V3).
    print_url : bool
        Whether to print the request URL.
    end_time : str
        End time for intraday data (for backward compatibility, unused in V3).
    ts : bool
        Time series flag (for backward compatibility, unused in V3).
    proxy : str
        Proxy URL for backward compatibility (unused in V3).
    start_date : str
        Start date (for backward compatibility, unused in V3).
    end_date : str
        End date (for backward compatibility, unused in V3).
    Returns
    -------
    pd.DataFrame
        DataFrame containing the realtime quote snapshot.
    """
    params = {
        "symbol": symbol,
        "exp": exp,
        "right": right,
        "strike": strike,
        "start_time": start_time,
        "print_url": print_url,
        "end_time": end_time,
        "ts": ts,
        "proxy": proxy,
        "start_date": start_date,
        "end_date": end_date,
        "opttick": opttick,
    }

    def _call_v2():
        from . import v2

        return v2.retrieve_quote_rt(**params, **kwargs)

    def _call_v3():
        from .v3 import endpoints

        return endpoints._retrieve_quote_rt(**params, **kwargs)

    res = _dispatch("retrieve_quote_rt", _call_v2, _call_v3)
    return _apply_patches("retrieve_quote_rt", res, **params, **kwargs)


def retrieve_bulk_quote_rt(
    symbol: str, exp: str = None, right: str = None, strike: float = None, *, print_url: bool = False, **kwargs
) -> pd.DataFrame:
    """
    Retrieve bulk realtime Quote snapshot for a symbol.

    Automatically handles ticker symbol changes (e.g., FB -> META).

    This is a snapshot query (current/realtime data), so it uses the current symbol.

    Parameters
    ----------
    symbol : str
        Underlying symbol (e.g., 'AAPL').
    exp : str
        Expiration date in 'YYYY-MM-DD' format.
    right : str
        Option right ('call' or 'put').
    strike : float
        Strike price of the option.
    Returns
    -------
    pd.DataFrame
        DataFrame containing the realtime quote snapshot.
    """
    use_v2 = _use_v2()
    _log_call("retrieve_bulk_quote_rt", use_v2)
    params = {
        "symbol": symbol,
        "exp": exp,
        "right": right,
        "strike": strike,
        "print_url": print_url,
    }
    if use_v2:
        logger.warning("Bulk realtime quotes not supported in V2 ThetaData API")
        res = None
    else:
        from .v3 import endpoints

        res = endpoints._retrieve_bulk_quote_rt(**params, **kwargs)

    return _apply_patches("retrieve_bulk_quote_rt", res, **params, **kwargs)


def retrieve_quote(
    symbol: str = None,
    end_date: str = None,
    exp: str = None,
    right: str = None,
    start_date: str = None,
    strike: float = None,
    start_time: str = None,
    print_url: bool = False,
    end_time: str = None,
    interval: str = None,
    proxy: str = None,
    ohlc_format: bool = True,
    *,
    opttick: str = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Retrieve historical Quote data for an option contract.

    Automatically handles ticker symbol changes (e.g., FB -> META).

    Parameters:
        symbol (str): Underlying asset ticker symbol.
        end_date (str): End date in 'YYYY-MM-DD' format.
        exp (str): Expiration date in 'YYYY-MM-DD' format.
        right (str): Option type - 'call', 'put', 'C', or 'P'.
        start_date (str): Start date in 'YYYY-MM-DD' format.
        strike (float): Strike price of the option.
        start_time (str): Start time for intraday filtering (for backward compatibility, unused in V3).
        print_url (bool): Whether to print the request URL.
        end_time (str): End time for intraday filtering (for backward compatibility, unused in V3).
        interval (str): Data interval (e.g., '1m', '5m', '30m').
        proxy (str): Proxy URL for distributed fetching (unused in V3).
        ohlc_format (bool): Format flag (for backward compatibility, unused in V3).
    Returns:
        pd.DataFrame: DataFrame containing the historical Quote data.
    """
    params = {
        "symbol": symbol,
        "end_date": end_date,
        "exp": exp,
        "right": right,
        "start_date": start_date,
        "strike": strike,
        "start_time": start_time,
        "print_url": print_url,
        "end_time": end_time,
        "interval": interval,
        "proxy": proxy,
        "ohlc_format": ohlc_format,
        "opttick": opttick,
    }

    def _call_v2():
        from . import v2

        return v2.retrieve_quote(**params, **kwargs)

    def _call_v3():
        from .v3 import endpoints

        return endpoints._retrieve_quote(**params, **kwargs)

    res = _dispatch("retrieve_quote", _call_v2, _call_v3)
    return _apply_patches("retrieve_quote", res, **params, **kwargs)


def retrieve_ohlc(
    symbol: str = None,
    end_date: str = None,
    exp: str = None,
    right: str = None,
    start_date: str = None,
    strike: float = None,
    start_time: str = None,
    print_url: bool = False,
    proxy: str = None,
    interval: str = None,
    *,
    opttick: str = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Retrieve historical OHLC data for an option contract.

    Automatically handles ticker symbol changes (e.g., FB -> META).

    Parameters:
        symbol (str): Underlying asset ticker symbol.
        end_date (str): End date in 'YYYY-MM-DD' format.
        exp (str): Expiration date in 'YYYY-MM-DD' format.
        right (str): Option type - 'call', 'put', or 'both'.
        start_date (str): Start date in 'YYYY-MM-DD' format.
        strike (float): Strike price of the option.
        start_time (str): Start time for intraday filtering (for backward compatibility, unused in V3).
        print_url (bool): Whether to print the request URL.
        proxy (str): Proxy URL for distributed fetching (unused in V3).
        interval (str): Data interval (e.g., '1m', '5m', etc.).
    Returns:
        pd.DataFrame: DataFrame containing the historical OHLC data.

    WARNING - INCOMPLETE V2 COMPATIBILITY:
        V2's retrieve_ohlc returned 6 additional quote-related columns that are missing in V3:
        - Bid_size
        - CloseBid (or Closebid)
        - Ask_size
        - CloseAsk (or Closeask)
        - Midpoint
        - Weighted_midpoint

        These columns are not available from V3's OHLC endpoint. To achieve full V2 compatibility,
        you would need to:
        1. Retrieve OHLC data (Open, High, Low, Close, Volume)
        2. Retrieve quote data for the same time range (bid/ask data)
        3. Merge the two datasets

        For now, this function returns only the OHLC columns. If you need the quote columns,
        use retrieve_quote() instead which returns the full quote data including bid/ask.
    """
    params = {
        "symbol": symbol,
        "end_date": end_date,
        "exp": exp,
        "right": right,
        "start_date": start_date,
        "strike": strike,
        "start_time": start_time,
        "print_url": print_url,
        "proxy": proxy,
        "interval": interval,
        "opttick": opttick,
    }

    def _call_v2():
        from . import v2

        return v2.retrieve_ohlc(**params, **kwargs)

    def _call_v3():
        from .v3 import endpoints

        return endpoints._retrieve_ohlc(**params, **kwargs)

    res = _dispatch("retrieve_ohlc", _call_v2, _call_v3)
    res = _enforce_single_option_listed_coverage(res, kind="ohlc", **params)
    return _apply_patches("retrieve_ohlc", res, **params, **kwargs)


def retrieve_option_ohlc(*args, **kwargs):
    """Retrieve historical option OHLC using V2 or V3 fallback."""

    def _call_v2():
        from . import v2

        return v2.retrieve_option_ohlc(*args, **kwargs)

    def _call_v3():
        logger.warning("retrieve_option_ohlc is not available in V3; using retrieve_ohlc instead")
        from .v3 import endpoints

        return endpoints._retrieve_ohlc(*args, **kwargs)

    res = _dispatch("retrieve_option_ohlc", _call_v2, _call_v3)
    return _apply_patches("retrieve_option_ohlc", res, *args, **kwargs)


def retrieve_eod_ohlc(
    symbol: str = None,
    end_date: str = None,
    exp: str = None,
    right: str = None,
    start_date: str = None,
    strike: float = None,
    print_url: bool = False,
    rt: bool = True,
    proxy: str = None,
    *,
    opttick: str = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Retrieve historical EOD OHLC data for an option contract.

    Automatically handles ticker symbol changes (e.g., FB -> META).

    Parameters:
        symbol (str): Underlying asset ticker symbol.
        end_date (str): End date in 'YYYY-MM-DD' format.
        exp (str): Expiration date in 'YYYY-MM-DD' format.
        right (str): Option type - 'call', 'put', 'C', or 'P'.
        start_date (str): Start date in 'YYYY-MM-DD' format.
        strike (float): Strike price of the option.
        print_url (bool): Whether to print the request URL.
        rt (bool): Real-time flag for compatibility (unused in V3).
        proxy (str): Proxy URL for distributed fetching (unused in V3).
    Returns:
        pd.DataFrame: DataFrame containing the EOD OHLC data.
    """
    params = {
        "symbol": symbol,
        "end_date": end_date,
        "exp": exp,
        "right": right,
        "start_date": start_date,
        "strike": strike,
        "print_url": print_url,
        "rt": rt,
        "proxy": proxy,
        "opttick": opttick,
    }

    def _call_v2():
        from . import v2

        return v2.retrieve_eod_ohlc(**params, **kwargs)

    def _call_v3():
        from .v3 import endpoints

        return endpoints._retrieve_eod_ohlc(**params, **kwargs)

    res = _dispatch("retrieve_eod_ohlc", _call_v2, _call_v3)
    res = _enforce_single_option_listed_coverage(res, kind="eod", **params)
    return _apply_patches("retrieve_eod_ohlc", res, **params, **kwargs)


def retrieve_bulk_eod(
    symbol: str = None,
    start_date: str = None,
    end_date: str = None,
    print_url: bool = False,
    proxy: str = None,
    *,
    exp: str = None,
    strike: float = None,
    right: str = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Retrieve bulk historical EOD OHLC data for option contracts.

    Automatically handles ticker symbol changes (e.g., FB -> META).

    Parameters:
        symbol (str): Underlying asset ticker symbol.
        exp (str): Expiration date in 'YYYY-MM-DD' format.
        start_date (str): Start date in 'YYYY-MM-DD' format.
        end_date (str): End date in 'YYYY-MM-DD' format.
        print_url (bool): Whether to print the request URL.
        proxy (str): Proxy URL for distributed fetching (unused in V3).
        expiration (str, optional): Specific expiration date to filter results.
        strike (float, optional): Strike price to filter results.
        right (str, optional): Option type - 'call', 'put', or 'both'.
            If right is None, retrieves data for both calls and puts.
    Returns:
        pd.DataFrame: DataFrame containing the bulk EOD OHLC data.
    """
    params = {
        "symbol": symbol,
        "start_date": start_date,
        "end_date": end_date,
        "print_url": print_url,
        "proxy": proxy,
        "exp": exp,
        "strike": strike,
        "right": right,
    }

    def _call_v2():
        from . import v2

        return v2.retrieve_bulk_eod(**params, **kwargs)

    def _call_v3():
        from .v3 import endpoints

        return endpoints._retrieve_bulk_eod(**params, **kwargs)

    res = _dispatch("retrieve_bulk_eod", _call_v2, _call_v3)
    return _apply_patches("retrieve_bulk_eod", res, **params, **kwargs)


def retrieve_openInterest(
    symbol: str = None,
    end_date: str = None,
    exp: str = None,
    right: str = None,
    start_date: str = None,
    strike: float = None,
    print_url: bool = False,
    proxy: str = None,
    at_date: str = None,
    *,
    opttick: str = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Retrieve Open Interest for an option over a date range or specific date.

    Automatically handles ticker symbol changes (e.g., FB -> META).

    Passing either start_date & end_date for range or at_date for specific date.
    If both are passed, raises ValueError.
    If range is passed, uses multithreading to fetch data for each date in range.
    If specific date is passed, fetches data for that date.

    Parameters
    ----------
    symbol : str
        Underlying symbol (e.g., 'AAPL').
    end_date : str
        End date in 'YYYY-MM-DD' format.
    exp : str
        Expiration date in 'YYYY-MM-DD' format.
    right : str
        Option right ('call' or 'put').
    start_date : str
        Start date in 'YYYY-MM-DD' format.
    strike : float
        Strike price of the option.
    print_url : bool
        Whether to print the request URL.
    proxy : str
        Proxy URL for backward compatibility (unused in V3).
    Returns
    -------
    pd.DataFrame
        DataFrame containing the open interest data with Datetime as a column.
    """
    params = {
        "symbol": symbol,
        "end_date": end_date,
        "exp": exp,
        "right": right,
        "start_date": start_date,
        "strike": strike,
        "print_url": print_url,
        "proxy": proxy,
        "at_date": at_date,
        "opttick": opttick,
    }

    def _call_v2():
        from . import v2

        return v2.retrieve_openInterest(**params, **kwargs)

    def _call_v3():
        from .v3 import endpoints

        return endpoints._retrieve_openInterest(**params, **kwargs)

    res = _dispatch("retrieve_openInterest", _call_v2, _call_v3)
    return _apply_patches("retrieve_openInterest", res, **params, **kwargs)


def retrieve_bulk_open_interest(
    symbol: str,
    exp: str = None,
    start_date: str = None,
    end_date: str = None,
    print_url: bool = False,
    proxy: str = None,
    right: str = None,
    strike: float = None,
    at_date: str = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Retrieve Bulk Open Interest for a symbol over a date range or specific date.

    Automatically handles ticker symbol changes (e.g., FB -> META).

    Passing either start_date & end_date for range or at_date for specific date.
    If both are passed, raises ValueError.
    If range is passed, uses multithreading to fetch data for each date in range.
    If specific date is passed, fetches data for that date.

    Omitting exp, right, strike fetches all contracts for the symbol.

    Parameters
    ----------
    symbol : str
        Underlying symbol (e.g., 'AAPL').
    exp : str
        Expiration date in 'YYYY-MM-DD' format.
    start_date : str
        Start date in 'YYYY-MM-DD' format.
    end_date : str
        End date in 'YYYY-MM-DD' format.
    print_url : bool
        Whether to print the request URL.
    proxy : str
        Proxy URL for backward compatibility (unused in V3).
    right : str
        Option right ('call' or 'put').
    strike : float
        Strike price of the option.
    Returns
    -------
    pd.DataFrame
        DataFrame containing the bulk open interest data.
    """
    params = {
        "symbol": symbol,
        "exp": exp,
        "start_date": start_date,
        "end_date": end_date,
        "print_url": print_url,
        "proxy": proxy,
        "right": right,
        "strike": strike,
        "at_date": at_date,
    }

    def _call_v2():
        from . import v2

        return v2.retrieve_bulk_open_interest(**params, **kwargs)

    def _call_v3():
        from .v3 import endpoints

        return endpoints._retrieve_bulk_open_interest(**params, **kwargs)

    res = _dispatch("retrieve_bulk_open_interest", _call_v2, _call_v3)
    return _apply_patches("retrieve_bulk_open_interest", res, **params, **kwargs)


def retrieve_chain_bulk(
    symbol: str = None,
    exp: str = None,
    date: str = None,
    right: str = None,
    strike: float = None,
    oi: bool = False,
    end_time: str = None,
    print_url: bool = False,
    proxy: str = None,
    start_date: str = None,
    end_date: str = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Retrieve bulk option chain data for a symbol on a specific date.

    Automatically handles ticker symbol changes (e.g., FB -> META).

    This function can also retrieve bulk open interest data if 'oi' is set to True.

    Parameters
    ----------
    symbol : str
        Underlying symbol (e.g., 'AAPL').
    exp : str
        Expiration date in 'YYYY-MM-DD' format.
    date : str
        Date for the chain bulk query in 'YYYY-MM-DD' format.
    right : str
        Option right ('call' or 'put').
    strike : float
        Strike price of the option.
    oi : bool
        If True, retrieves open interest data instead of chain data.
    end_time : str
        End time in 'HH:MM:SS' format.
    proxy : str
        Proxy URL for backward compatibility (unused in V3).

    Returns
    -------
    pd.DataFrame
        DataFrame containing the bulk option chain data.
    """
    params = {
        "symbol": symbol,
        "exp": exp,
        "date": date,
        "right": right,
        "strike": strike,
        "oi": oi,
        "end_time": end_time,
        "print_url": print_url,
        "proxy": proxy,
        "start_date": start_date,
        "end_date": end_date,
    }

    def _call_v2():
        from . import v2

        return v2.retrieve_chain_bulk(**params, **kwargs)

    def _call_v3():
        from .v3 import endpoints

        return endpoints._retrieve_chain_bulk(**params, **kwargs)

    res = _dispatch("retrieve_chain_bulk", _call_v2, _call_v3)
    return _apply_patches("retrieve_chain_bulk", res, **params, **kwargs)


def list_contracts(symbol: str, date: str = None, print_url: bool = False, proxy: str = None, **kwargs) -> pd.DataFrame:
    """
    Retrieve current option contracts for a symbol.

    Automatically handles ticker symbol changes (e.g., FB -> META).

    Args:
        symbol (str): The underlying asset symbol.
        date (str): The date for which to retrieve contracts (YYYY-MM-DD).
        print_url (bool): Whether to print the request URL.
        proxy (str): Proxy URL for backward compatibility (unused in V3).

    Returns:
        pd.DataFrame: DataFrame containing the option contracts.

    """
    params = {
        "symbol": symbol,
        "date": date,
        "print_url": print_url,
        "proxy": proxy,
    }

    def _call_v2():
        from . import v2

        return v2.list_contracts(**params, **kwargs)

    def _call_v3():
        from .v3 import endpoints

        return endpoints._list_contracts(**params, **kwargs)

    res = _dispatch("list_contracts", _call_v2, _call_v3)
    return _apply_patches("list_contracts", res, **params, **kwargs)


def list_dates(
    symbol: str = None,
    exp: str = None,
    right: str = None,
    strike: float = None,
    *,
    opttick: str = None,
    print_url: bool = False,
    **kwargs,
) -> pd.DataFrame:
    """
    Retrieve list of available dates for an option contract.

    Automatically handles ticker symbol changes (e.g., FB  META).

    Parameters
    ----------
    symbol : str
        Underlying symbol (e.g., 'AAPL').
    exp : str
        Expiration date in 'YYYY-MM-DD' format.
    right : str
        Option right ('call' or 'put').
    strike : float
        Strike price of the option.
    Returns
    -------
    pd.DataFrame
        DataFrame containing the list of available dates.
    """
    params = {
        "symbol": symbol,
        "exp": exp,
        "right": right,
        "strike": strike,
        "opttick": opttick,
        "print_url": print_url,
    }

    def _call_v2():
        from . import v2

        return v2.list_dates(**params, **kwargs)

    def _call_v3():
        from .v3 import endpoints

        return endpoints._list_dates(**params, **kwargs)

    res = _dispatch("list_dates", _call_v2, _call_v3)
    return _apply_patches("list_dates", res, **params, **kwargs)


def ping_proxy(*args: Any, detail: bool = False, **kwargs: Any) -> Any:
    """Health-check active terminal via proxy and fail over if alternate is healthy.

    Pings the currently active terminal (v2 or v3). If that check fails and
    ``THETADATA_AUTO_FAILOVER`` is enabled, probes the alternate terminal once;
    when the alternate returns HTTP 200, flips ``THETADATA_USE_V3`` in-process
    and returns the healthy alternate result.

    Args:
        *args: Positional arguments forwarded to ``ping_proxy_v2`` / ``ping_proxy_v3``.
        detail: When True, return the full ``PingProxyResult``; else return ``bool``.
        **kwargs: Keyword arguments forwarded to ``ping_proxy_v2`` / ``ping_proxy_v3``.

    Returns:
        ``PingProxyResult`` when ``detail=True``, otherwise ``bool``.
    """
    use_v2 = _use_v2()
    _log_call("ping_proxy", use_v2)
    res = _probe_terminal(use_v2, *args, **kwargs)
    is_ok = bool(res.ok) if hasattr(res, "ok") else bool(res)
    if not is_ok:
        reason = res.message() if hasattr(res, "message") else str(res)
        switched, alt_res = _try_failover(use_v2, f"ping_proxy: {reason}", *args, **kwargs)
        if switched:
            ## If another thread already flipped versions, probe the newly active terminal
            res = alt_res if alt_res is not None else _probe_terminal(not use_v2, *args, **kwargs)

    res = _apply_patches("ping_proxy", res, *args, **kwargs)
    if detail:
        return res
    if hasattr(res, "ok"):
        return res.ok
    return bool(res)


def quote_to_eod_patch(
    symbol: str,
    end_date: str,
    exp: str,
    right: str,
    start_date: str,
    strike: float,
    print_url=False,
    *,
    quote_func=None,
    **kwargs,
) -> pd.DataFrame:
    """
    Retrieve end-of-day quote data for a specific option contract.
    Sometimes ThetaData EOD API has issues with parsing. If the specific error is caught,
    this function will try to retrieve the quote data and convert it to EOD format.
    Parameters
    ----------
    symbol : str
        The root symbol of the option (e.g., 'AAPL').
    end_date : str
        The end date for the data retrieval in 'YYYY-MM-DD' format.
    exp : str
        The expiration date of the option in 'YYYY-MM-DD' format.
    right : str
        The option type, either 'c' for call or 'p' for put.
    start_date : str
        The start date for the data retrieval in 'YYYY-MM-DD' format.
    strike : float
        The strike price of the option.
    print_url : bool, optional
        Whether to print the URL used for the data request (default is False).
    Returns
    -------
    pd.DataFrame
        End-of-day quote columns for listed sessions in the request window.
        Extra days not on ``list_dates`` are dropped. Missing listed sessions
        are omitted unless ``SETTINGS.listed_session_not_found`` is ``raise``.
    """
    if quote_func is None:
        quote_func = retrieve_quote

    try:
        q = quote_func(
            symbol=symbol,
            end_date=end_date,
            exp=exp,
            right=right,
            start_date=start_date,
            strike=strike,
            print_url=print_url,
            interval="1d",
        )
    except ThetaDataNotFound:
        q = pd.DataFrame()
        q.index = pd.DatetimeIndex([])
    q.index = add_eod_timestamp(q.index)
    if not q.empty:
        q_to_eod = q[
            [
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
                "Bid_size",
                "Closebid",
                "Ask_size",
                "Closeask",
                "Midpoint",
                "Weighted_midpoint",
            ]
        ]
    else:
        q_to_eod = pd.DataFrame(
            columns=[
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
                "Bid_size",
                "Closebid",
                "Ask_size",
                "Closeask",
                "Midpoint",
                "Weighted_midpoint",
            ]
        )
    q_to_eod.rename(
        columns={
            "Closebid": "CloseBid",
            "Closeask": "CloseAsk",
        },
        inplace=True,
    )
    q_to_eod.index = pd.to_datetime(q_to_eod.index)
    q_to_eod.index.name = "Datetime"
    from dbase.DataAPI.ThetaData.v3.utils import enforce_listed_session_coverage

    q_to_eod = enforce_listed_session_coverage(
        q_to_eod,
        start_date=start_date,
        end_date=end_date,
        symbol=symbol,
        exp=exp,
        right=right,
        strike=strike,
        endpoint=_hist_endpoint_for_kind("quote"),
        interval="1d",
    )
    return _apply_patches(
        "quote_to_eod_patch",
        q_to_eod,
        symbol=symbol,
        end_date=end_date,
        exp=exp,
        right=right,
        start_date=start_date,
        strike=strike,
        print_url=print_url,
        quote_func=quote_func,
        **kwargs,
    )


__all__ = [
    "retrieve_quote_rt",
    "retrieve_bulk_quote_rt",
    "retrieve_quote",
    "retrieve_ohlc",
    "retrieve_eod_ohlc",
    "retrieve_bulk_eod",
    "retrieve_openInterest",
    "retrieve_bulk_open_interest",
    "retrieve_chain_bulk",
    "list_contracts",
    "list_dates",
    "ping_proxy",
    "get_theta_version",
    "set_theta_version",
    "set_use_proxy",
    "get_proxy_url",
    "resample",
    "bootstrap_ohlc",
    "convert_time_to_miliseconds",
    "extract_numeric_value",
    "identify_length",
    "raise_thetadata_exception",
    "enforce_bus_hours",
    "add_eod_timestamp",
    "quote_to_eod_patch",
    "set_should_schedule",
    "is_theta_data_retrieval_successful",
]
