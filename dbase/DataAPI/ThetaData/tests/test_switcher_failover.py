"""Unit tests for ThetaData switcher version toggle and dynamic v2/v3 failover.

Verifies in-process ``THETADATA_USE_V3`` getters/setters, health-check failover
in ``ping_proxy``, and single-shot failover for switcher data calls on terminal
outages (474, 571, 502/503/504 gateway errors, connection errors) while leaving
ordinary per-contract errors (472, 473) untouched.

Core Functions:
    _make_ping_result: Build a synthetic ``PingProxyResult`` for test doubles.
"""

from typing import Optional

import pandas as pd
import pytest
import requests

from dbase.DataAPI.ThetaData import (
    PingProxyResult,
    get_theta_version,
    ping_proxy,
    set_theta_version,
)
from dbase.DataAPI.ThetaData import proxy as theta_proxy
from dbase.DataAPI.ThetaData import switcher
from dbase.DataAPI.ThetaData import v2 as theta_v2
from dbase.DataAPI.ThetaData.v3 import endpoints as theta_v3_endpoints
from dbase.DataAPI.ThetaExceptions import (
    ThetaDataDisconnected,
    ThetaDataInvalidParameter,
    ThetaDataNotFound,
    ThetaDataServerRestart,
    ThetaDataUnknownError,
)


def _make_ping_result(
    *,
    ok: bool,
    theta_status_code: Optional[int],
    proxy_http_status: int = 200,
    theta_url: str = "http://127.0.0.1:25510/v2/system/mdds/status",
    error: Optional[str] = None,
) -> PingProxyResult:
    """Create a synthetic ``PingProxyResult`` for offline switcher tests.

    Args:
        ok: Overall health-check boolean.
        theta_status_code: Embedded Theta status code (or None on proxy HTTP error).
        proxy_http_status: Outer HTTP status from ThetaProxy.
        theta_url: Upstream terminal URL probed.
        error: Optional error summary.

    Returns:
        Populated ``PingProxyResult`` instance.
    """
    return PingProxyResult(
        ok=ok,
        proxy_http_status=proxy_http_status,
        proxy_ok=proxy_http_status == 200,
        theta_status_code=theta_status_code,
        theta_ok=theta_status_code == 200,
        theta_url=theta_url,
        error=error,
    )


@pytest.fixture(autouse=True)
def _reset_theta_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure every test starts from deterministic v2 default with failover enabled.

    An empty ``THETADATA_NETWORK_PROBE`` disables the background path probe so
    existing failover tests cannot launch ``network_probe.sh``.
    """
    monkeypatch.delenv("THETADATA_USE_V3", raising=False)
    monkeypatch.delenv("THETADATA_AUTO_FAILOVER", raising=False)
    monkeypatch.setenv("THETADATA_NETWORK_PROBE", "")
    switcher._PATH_PROBE_STARTED = False
    switcher._PATH_PROBE_WARNED = False


def test_get_and_set_theta_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """Version helpers read and update THETADATA_USE_V3 cleanly."""
    assert get_theta_version() == "v2"

    assert set_theta_version("v3") == "v3"
    assert get_theta_version() == "v3"

    assert set_theta_version(" V2 ") == "v2"
    assert get_theta_version() == "v2"

    monkeypatch.setenv("THETADATA_USE_V3", "True")
    assert get_theta_version() == "v3"


@pytest.mark.parametrize("bad_value", ["", "v1", "v4", "default", "2"])
def test_set_theta_version_rejects_invalid_values(bad_value: str) -> None:
    """Invalid version values raise ValueError without mutating current version."""
    set_theta_version("v2")
    with pytest.raises(ValueError, match="expected 'v2' or 'v3'"):
        set_theta_version(bad_value)
    assert get_theta_version() == "v2"


def test_ping_proxy_fails_over_v2_to_v3_on_474(monkeypatch: pytest.MonkeyPatch) -> None:
    """When v2 returns 474 and v3 returns 200, ping_proxy flips to v3 and returns OK."""
    v2_fail = _make_ping_result(
        ok=False,
        theta_status_code=474,
        theta_url="http://127.0.0.1:25510/v2/system/mdds/status",
        error="Theta returned status 474",
    )
    v3_ok = _make_ping_result(
        ok=True,
        theta_status_code=200,
        theta_url="http://127.0.0.1:25503/v3/option/list/symbols",
    )
    monkeypatch.setattr(theta_proxy, "ping_proxy_v2", lambda *a, **k: v2_fail)
    monkeypatch.setattr(theta_proxy, "ping_proxy_v3", lambda *a, **k: v3_ok)

    res = ping_proxy(detail=True)
    assert res.ok is True
    assert res.theta_url == v3_ok.theta_url
    assert get_theta_version() == "v3"


def test_ping_proxy_fails_over_v3_to_v2_on_502(monkeypatch: pytest.MonkeyPatch) -> None:
    """When active v3 returns 502 and v2 returns 200, ping_proxy flips back to v2."""
    set_theta_version("v3")
    v3_fail = _make_ping_result(
        ok=False,
        theta_status_code=None,
        proxy_http_status=502,
        theta_url="http://127.0.0.1:25503/v3/option/list/symbols",
        error="Proxy wrapper returned HTTP 502",
    )
    v2_ok = _make_ping_result(
        ok=True,
        theta_status_code=200,
        theta_url="http://127.0.0.1:25510/v2/system/mdds/status",
    )
    monkeypatch.setattr(theta_proxy, "ping_proxy_v3", lambda *a, **k: v3_fail)
    monkeypatch.setattr(theta_proxy, "ping_proxy_v2", lambda *a, **k: v2_ok)

    assert ping_proxy() is True
    assert get_theta_version() == "v2"


def test_ping_proxy_does_not_flip_when_both_terminals_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If both v2 and v3 fail, keep current version and return original failure."""
    v2_fail = _make_ping_result(ok=False, theta_status_code=474, error="v2 474")
    v3_fail = _make_ping_result(
        ok=False,
        theta_status_code=None,
        proxy_http_status=502,
        theta_url="http://127.0.0.1:25503/v3/option/list/symbols",
        error="v3 502",
    )
    monkeypatch.setattr(theta_proxy, "ping_proxy_v2", lambda *a, **k: v2_fail)
    monkeypatch.setattr(theta_proxy, "ping_proxy_v3", lambda *a, **k: v3_fail)

    res = ping_proxy(detail=True)
    assert res.ok is False
    assert res.error == "v2 474"
    assert get_theta_version() == "v2"


def test_ping_proxy_respects_auto_failover_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When THETADATA_AUTO_FAILOVER=false, ping_proxy never probes alternate terminal."""
    monkeypatch.setenv("THETADATA_AUTO_FAILOVER", "false")
    v2_fail = _make_ping_result(ok=False, theta_status_code=474, error="v2 474")
    v3_called = False

    def _v3_ping(*args, **kwargs):
        nonlocal v3_called
        v3_called = True
        return _make_ping_result(ok=True, theta_status_code=200)

    monkeypatch.setattr(theta_proxy, "ping_proxy_v2", lambda *a, **k: v2_fail)
    monkeypatch.setattr(theta_proxy, "ping_proxy_v3", _v3_ping)

    assert ping_proxy() is False
    assert v3_called is False
    assert get_theta_version() == "v2"


@pytest.mark.parametrize(
    "terminal_exc",
    [
        ThetaDataDisconnected("Disconnected from the server."),
        ThetaDataServerRestart("Server is restarting."),
        requests.exceptions.ConnectionError("Connection refused"),
        ThetaDataUnknownError("Unknown error occurred. Status code: 502, Message: Bad Gateway"),
    ],
)
def test_data_call_fails_over_on_terminal_down_errors(
    monkeypatch: pytest.MonkeyPatch,
    terminal_exc: Exception,
) -> None:
    """Data calls flip to healthy alternate terminal and retry once on terminal outages."""
    expected_df = pd.DataFrame({"Midpoint": [1.25]})
    v3_ok = _make_ping_result(
        ok=True,
        theta_status_code=200,
        theta_url="http://127.0.0.1:25503/v3/option/list/symbols",
    )

    def _v2_fail(**kwargs):
        raise terminal_exc

    monkeypatch.setattr(theta_v2, "retrieve_quote_rt", _v2_fail)
    monkeypatch.setattr(theta_v3_endpoints, "_retrieve_quote_rt", lambda **k: expected_df)
    monkeypatch.setattr(theta_proxy, "ping_proxy_v3", lambda *a, **k: v3_ok)
    monkeypatch.setattr(switcher, "_apply_patches", lambda _fn, res, *a, **k: res)

    res = switcher.retrieve_quote_rt(symbol="AAPL", exp="2026-12-18", right="c", strike=200.0)
    assert res.equals(expected_df)
    assert get_theta_version() == "v3"


@pytest.mark.parametrize(
    "non_outage_exc",
    [
        ThetaDataNotFound("472 no data for contract"),
        ThetaDataInvalidParameter("473 invalid strike"),
        ThetaDataUnknownError("Unknown error occurred. Status code: 400, Message: bad"),
    ],
)
def test_data_call_does_not_fail_over_on_contract_or_param_errors(
    monkeypatch: pytest.MonkeyPatch,
    non_outage_exc: Exception,
) -> None:
    """Per-contract 472/473/400 errors propagate without probing or flipping versions."""
    probe_called = False

    def _v2_fail(**kwargs):
        raise non_outage_exc

    def _unexpected_probe(*args, **kwargs):
        nonlocal probe_called
        probe_called = True
        return _make_ping_result(ok=True, theta_status_code=200)

    monkeypatch.setattr(theta_v2, "list_dates", _v2_fail)
    monkeypatch.setattr(theta_proxy, "ping_proxy_v3", _unexpected_probe)

    with pytest.raises(type(non_outage_exc)):
        switcher.list_dates(symbol="AAPL", exp="2026-12-18", right="c", strike=200.0)

    assert probe_called is False
    assert get_theta_version() == "v2"


def test_data_call_re_raises_when_both_terminals_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When alternate probe also fails, re-raise original error and keep version unchanged."""
    v3_endpoint_called = False

    def _v2_fail(**kwargs):
        raise ThetaDataDisconnected("v2 474")

    def _v3_endpoint(**kwargs):
        nonlocal v3_endpoint_called
        v3_endpoint_called = True
        return pd.DataFrame()

    v3_fail = _make_ping_result(ok=False, theta_status_code=474, error="v3 474")
    monkeypatch.setattr(theta_v2, "retrieve_quote_rt", _v2_fail)
    monkeypatch.setattr(theta_v3_endpoints, "_retrieve_quote_rt", _v3_endpoint)
    monkeypatch.setattr(theta_proxy, "ping_proxy_v3", lambda *a, **k: v3_fail)

    with pytest.raises(ThetaDataDisconnected, match="v2 474"):
        switcher.retrieve_quote_rt(symbol="AAPL", exp="2026-12-18", right="c", strike=200.0)

    assert v3_endpoint_called is False
    assert get_theta_version() == "v2"


def test_data_call_respects_auto_failover_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabling THETADATA_AUTO_FAILOVER skips failover probe on data calls."""
    monkeypatch.setenv("THETADATA_AUTO_FAILOVER", "false")
    probe_called = False

    def _v2_fail(**kwargs):
        raise ThetaDataDisconnected("v2 474")

    def _unexpected_probe(*args, **kwargs):
        nonlocal probe_called
        probe_called = True
        return _make_ping_result(ok=True, theta_status_code=200)

    monkeypatch.setattr(theta_v2, "retrieve_quote_rt", _v2_fail)
    monkeypatch.setattr(theta_proxy, "ping_proxy_v3", _unexpected_probe)

    with pytest.raises(ThetaDataDisconnected):
        switcher.retrieve_quote_rt(symbol="AAPL", exp="2026-12-18", right="c", strike=200.0)

    assert probe_called is False
    assert get_theta_version() == "v2"


def test_retrieve_bulk_quote_rt_does_not_fail_back_to_v2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V3-only retrieve_bulk_quote_rt propagates outage rather than returning V2 None."""
    set_theta_version("v3")

    def _v3_fail(**kwargs):
        raise ThetaDataDisconnected("v3 474")

    monkeypatch.setattr(theta_v3_endpoints, "_retrieve_bulk_quote_rt", _v3_fail)

    with pytest.raises(ThetaDataDisconnected):
        switcher.retrieve_bulk_quote_rt(symbol="AAPL")
    assert get_theta_version() == "v3"


class _ProbeProcess:
    """Stand-in for ``Popen``. Waiting would mean the ping blocked on traceroute."""

    def wait(self, timeout: Optional[float] = None) -> int:
        raise AssertionError("path probe must not be waited on")

    def communicate(self, *args, **kwargs):
        raise AssertionError("path probe must not be waited on")


def _both_terminals_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force v2 and v3 health checks to fail."""
    monkeypatch.setattr(
        theta_proxy,
        "ping_proxy_v2",
        lambda *a, **k: _make_ping_result(ok=False, theta_status_code=474, error="v2 474"),
    )
    monkeypatch.setattr(
        theta_proxy,
        "ping_proxy_v3",
        lambda *a, **k: _make_ping_result(
            ok=False,
            theta_status_code=503,
            theta_url="http://127.0.0.1:25503/v3/stock/list/symbols",
            error="v3 503",
        ),
    )


def test_both_down_spawns_path_probe_once_without_waiting(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Both-down forks the probe once and returns the original ping failure."""
    script = tmp_path / "network_probe.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("THETADATA_NETWORK_PROBE", str(script))
    calls = []

    def _popen(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return _ProbeProcess()

    monkeypatch.setattr(switcher.subprocess, "Popen", _popen)
    _both_terminals_down(monkeypatch)

    res = ping_proxy(detail=True)
    assert res.ok is False
    assert res.error == "v2 474"
    assert get_theta_version() == "v2"
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd[0] == str(script)
    assert "--once-window" in cmd and "900" in cmd
    assert "nexus-api.thetadata.us" in cmd
    assert kwargs["start_new_session"] is True

    ping_proxy(detail=True)
    assert len(calls) == 1


def test_healthy_failover_does_not_spawn_path_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """A healthy alternate terminal is a failover, not a path outage."""
    script = tmp_path / "network_probe.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("THETADATA_NETWORK_PROBE", str(script))

    def _popen(*args, **kwargs):
        raise AssertionError("spawned")

    monkeypatch.setattr(switcher.subprocess, "Popen", _popen)
    monkeypatch.setattr(
        theta_proxy,
        "ping_proxy_v2",
        lambda *a, **k: _make_ping_result(ok=False, theta_status_code=474, error="v2 474"),
    )
    monkeypatch.setattr(
        theta_proxy,
        "ping_proxy_v3",
        lambda *a, **k: _make_ping_result(ok=True, theta_status_code=200),
    )

    assert ping_proxy() is True
    assert get_theta_version() == "v3"


def test_failover_opt_out_does_not_spawn_path_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Disabled failover never reaches the both-down branch."""
    script = tmp_path / "network_probe.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("THETADATA_NETWORK_PROBE", str(script))
    monkeypatch.setenv("THETADATA_AUTO_FAILOVER", "false")

    def _popen(*args, **kwargs):
        raise AssertionError("spawned")

    monkeypatch.setattr(switcher.subprocess, "Popen", _popen)
    _both_terminals_down(monkeypatch)

    assert ping_proxy() is False
    assert get_theta_version() == "v2"


def test_missing_probe_script_keeps_ping_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing script logs once and still returns the original terminal failure."""
    monkeypatch.setenv("THETADATA_NETWORK_PROBE", "/no/such/network_probe.sh")
    notes: list = []

    def _warning(msg, *args, **kwargs):
        notes.append(msg % args if args else str(msg))

    monkeypatch.setattr(switcher.logger, "warning", _warning)
    _both_terminals_down(monkeypatch)

    first = ping_proxy(detail=True)
    second = ping_proxy(detail=True)

    assert first.ok is False and first.error == "v2 474"
    assert second.ok is False
    assert sum("script missing" in note for note in notes) == 1
