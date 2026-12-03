# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest

from earthkit.utils.config import CONFIG, config, is_provenance_enabled
from earthkit.utils.provenance import is_provenance_enabled as pkg_is_provenance_enabled


def test_provenance_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that track-provenance defaults to False.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture to ensure environment variables do not interfere.

    Returns
    -------
    None
        This test does not return a value.
    """
    monkeypatch.delenv("EARTHKIT_UTILS_TRACK_PROVENANCE", raising=False)
    with config.temporary():
        config.reset("track-provenance")
        assert config.get("track-provenance") is False
        assert is_provenance_enabled() is False
        assert pkg_is_provenance_enabled() is False


def test_provenance_temporary_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify temporary enable/disable transitions for track-provenance.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture to ensure environment variables do not interfere.

    Returns
    -------
    None
        This test does not return a value.
    """
    monkeypatch.delenv("EARTHKIT_UTILS_TRACK_PROVENANCE", raising=False)
    assert CONFIG is config

    with config.temporary():
        config.reset("track-provenance")
        assert is_provenance_enabled() is False

        with config.temporary():
            config.set("track-provenance", True)
            assert config.get("track-provenance") is True
            assert is_provenance_enabled() is True
            assert pkg_is_provenance_enabled() is True

        assert config.get("track-provenance") is False
        assert is_provenance_enabled() is False


def test_provenance_temporary_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify passing track-provenance directly as a temporary kwarg.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture to ensure environment variables do not interfere.

    Returns
    -------
    None
        This test does not return a value.
    """
    monkeypatch.delenv("EARTHKIT_UTILS_TRACK_PROVENANCE", raising=False)
    with config.temporary():
        config.reset("track-provenance")
        assert is_provenance_enabled() is False

        with config.temporary(**{"track-provenance": True}):
            assert is_provenance_enabled() is True

        assert is_provenance_enabled() is False


def test_provenance_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify EARTHKIT_UTILS_TRACK_PROVENANCE environment variable override.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture used to set the environment variable.

    Returns
    -------
    None
        This test does not return a value.
    """
    with config.temporary():
        config.reset("track-provenance")
        assert is_provenance_enabled() is False

        monkeypatch.setenv("EARTHKIT_UTILS_TRACK_PROVENANCE", "true")
        assert is_provenance_enabled() is True

        monkeypatch.setenv("EARTHKIT_UTILS_TRACK_PROVENANCE", "false")
        assert config.get("track-provenance") is False
        assert is_provenance_enabled() is False
