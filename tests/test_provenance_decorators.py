# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from earthkit.utils.config import config
from earthkit.utils.decorators import with_provenance, with_provenance_message
from earthkit.utils.provenance import (
    PROVENANCE_ATTR,
    FunctionCallProvenanceItem,
    MessageProvenanceItem,
    ProvenanceGraph,
    append_to_provenance,
    clear_provenance,
    get_provenance,
    merge_provenance,
    register_provenance_adapter,
)


class _DummyField:
    """Minimal Field-like object storing provenance in ``_provenance``."""

    def __init__(self, data: Any = None) -> None:
        self.data = data
        self._provenance: ProvenanceGraph | None = None


class _DummyXarrayDataset:
    """Minimal xarray-like Dataset stub without requiring xarray installed."""

    __module__ = "xarray.core.dataset"

    def __init__(self, attrs: dict[str, Any] | None = None) -> None:
        self.attrs: dict[str, Any] = dict(attrs or {})


class _CustomContainer:
    """Custom object type for testing ``register_provenance_adapter``."""

    def __init__(self) -> None:
        self.custom_graph: ProvenanceGraph | None = None


def test_short_circuit_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify decorators and helpers are no-ops when track-provenance is False.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture to clear env overrides.

    Returns
    -------
    None
        This test does not return a value.
    """
    monkeypatch.delenv("EARTHKIT_UTILS_TRACK_PROVENANCE", raising=False)

    @with_provenance
    def step(field: _DummyField) -> _DummyField:
        return _DummyField(field.data)

    @with_provenance_message("milestone")
    def step_msg(field: _DummyField) -> _DummyField:
        return _DummyField(field.data)

    with config.temporary():
        config.reset("track-provenance")
        src = _DummyField(1)
        out1 = step(src)
        out2 = step_msg(out1)
        append_to_provenance(out2, MessageProvenanceItem("manual", "ignored"))
        merge_provenance(out2, [src])

        assert get_provenance(out1) is None
        assert get_provenance(out2) is None


def test_with_provenance_and_merging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify @with_provenance captures calls, merges inputs, and updates output.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture to clear env overrides.

    Returns
    -------
    None
        This test does not return a value.
    """
    monkeypatch.delenv("EARTHKIT_UTILS_TRACK_PROVENANCE", raising=False)

    @with_provenance
    def scale(field: _DummyField, factor: float) -> _DummyField:
        return _DummyField(field.data * factor)

    @with_provenance(name="combine_fields")
    def combine(left: _DummyField, right: _DummyField) -> _DummyField:
        return _DummyField((left.data, right.data))

    with config.temporary(**{"track-provenance": True}):
        f1 = _DummyField(np.ones((2, 2)))
        f2 = _DummyField(np.zeros((2, 2)))

        f1_scaled = scale(f1, 2.0)
        f2_scaled = scale(f2, 3.0)
        combined = combine(f1_scaled, f2_scaled)

        graph = get_provenance(combined)
        assert graph is not None
        assert len(graph) == 3
        leaves = graph.leaves()
        assert len(leaves) == 1
        leaf_item = graph.get_node(leaves[0]).item
        assert isinstance(leaf_item, FunctionCallProvenanceItem)
        assert leaf_item.name == "combine_fields"
        assert leaf_item.function == "combine"
        assert len(graph.parents(leaves[0])) == 2


def test_with_provenance_message_and_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify @with_provenance_message and clear_provenance on _DummyField.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture to clear env overrides.

    Returns
    -------
    None
        This test does not return a value.
    """
    monkeypatch.delenv("EARTHKIT_UTILS_TRACK_PROVENANCE", raising=False)

    @with_provenance_message("Applied bias adjustment", name="bias_adj")
    def adjust(field: _DummyField) -> _DummyField:
        return _DummyField(field.data)

    with config.temporary(**{"track-provenance": True}):
        out = adjust(_DummyField(1))
        graph = get_provenance(out)
        assert graph is not None
        assert len(graph) == 1
        item = graph.nodes[0].item
        assert isinstance(item, MessageProvenanceItem)
        assert item.name == "bias_adj"
        assert item.message == "Applied bias adjustment"

        clear_provenance(out)
        assert get_provenance(out) is None


def test_xarray_like_dispatch_and_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify polymorphic dispatch for xarray-like objects with existing history.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture to clear env overrides.

    Returns
    -------
    None
        This test does not return a value.
    """
    monkeypatch.delenv("EARTHKIT_UTILS_TRACK_PROVENANCE", raising=False)

    @with_provenance_message("Computed anomaly")
    def anomaly(ds: _DummyXarrayDataset) -> _DummyXarrayDataset:
        return _DummyXarrayDataset(attrs=ds.attrs)

    with config.temporary(**{"track-provenance": True}):
        ds = _DummyXarrayDataset(attrs={"history": "2024-01-01T00:00:00Z: cdo sub"})
        out = anomaly(ds)

        assert PROVENANCE_ATTR in out.attrs
        assert "2024-01-01T00:00:00Z: cdo sub" in out.attrs["history"]
        assert "Computed anomaly" in out.attrs["history"]

        graph = get_provenance(out)
        assert graph is not None
        assert len(graph) == 2

        clear_provenance(out)
        assert PROVENANCE_ATTR not in out.attrs


def test_unsupported_types_passthrough_and_custom_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unsupported types pass through safely and custom adapters work.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture to clear env overrides.

    Returns
    -------
    None
        This test does not return a value.
    """
    monkeypatch.delenv("EARTHKIT_UTILS_TRACK_PROVENANCE", raising=False)

    register_provenance_adapter(
        predicate=lambda obj: isinstance(obj, _CustomContainer),
        get_graph=lambda obj: obj.custom_graph.copy() if obj.custom_graph else None,
        set_graph=lambda obj, g: (setattr(obj, "custom_graph", g), obj)[1],
        clear_graph=lambda obj: (setattr(obj, "custom_graph", None), obj)[1],
    )

    with config.temporary(**{"track-provenance": True}):
        arr = np.array([1, 2, 3])
        assert append_to_provenance(arr, MessageProvenanceItem("op", "msg")) is arr
        assert merge_provenance(arr, [_DummyField(1)]) is arr
        assert clear_provenance(arr) is arr
        assert get_provenance(arr) is None

        custom = _CustomContainer()
        append_to_provenance(custom, MessageProvenanceItem("custom_op", "recorded"))
        graph = get_provenance(custom)
        assert graph is not None
        assert len(graph) == 1
        clear_provenance(custom)
        assert get_provenance(custom) is None
