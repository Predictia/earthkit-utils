# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from earthkit.utils.provenance import (
    BaseProvenanceItem,
    FunctionCallProvenanceItem,
    MessageProvenanceItem,
    ProvenanceItem,
    RawProvenanceItem,
    RichProvenanceItem,
)


class _DummyArray:
    """Minimal object with shape and dtype for summary testing."""

    shape = (4, 5)
    dtype = "float32"


class _BrokenRepr:
    """Object whose __repr__ raises an exception."""

    def __repr__(self) -> str:
        """Raise an error when formatted as repr.

        Returns
        -------
        str
            Never returns.
        """
        raise RuntimeError("broken repr")


def test_base_provenance_item_is_abstract() -> None:
    """Verify BaseProvenanceItem cannot be instantiated directly.

    Returns
    -------
    None
        This test does not return a value.
    """
    with pytest.raises(TypeError):
        BaseProvenanceItem("op")  # type: ignore[abstract]


def test_datetime_utc_normalization() -> None:
    """Verify naive and non-UTC datetimes are normalized to UTC.

    Returns
    -------
    None
        This test does not return a value.
    """
    default_item = MessageProvenanceItem(name="step", message="done")
    assert default_item.datetime.tzinfo == timezone.utc

    naive_dt = datetime(2026, 3, 1, 12, 0, 0)
    naive_item = MessageProvenanceItem(name="step", message="done", dt=naive_dt)
    assert naive_item.datetime == datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)

    cet = timezone(timedelta(hours=2))
    aware_dt = datetime(2026, 3, 1, 14, 0, 0, tzinfo=cet)
    aware_item = MessageProvenanceItem(name="step", message="done", dt=aware_dt)
    assert aware_item.datetime == datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_raw_provenance_item_roundtrip_and_cf() -> None:
    """Verify RawProvenanceItem JSON round-trip and CF string output.

    Returns
    -------
    None
        This test does not return a value.
    """
    dt = datetime(2025, 1, 15, 8, 30, 0, tzinfo=timezone.utc)
    legacy = "2025-01-15T08:30:00Z: cdo sellonlatbox,-10,10,35,45 in.nc out.nc"
    item = RawProvenanceItem(raw=legacy, dt=dt)

    payload = json.loads(json.dumps(item.to_json()))
    assert payload["type"] == "raw"
    assert payload["raw"] == legacy
    assert payload["datetime"] == "2025-01-15T08:30:00Z"

    restored = BaseProvenanceItem.from_json(payload)
    assert isinstance(restored, RawProvenanceItem)
    assert restored == item
    assert RawProvenanceItem.from_json(payload) == item
    assert item.to_cf_string() == legacy


def test_rich_provenance_item_roundtrip_and_cf() -> None:
    """Verify RichProvenanceItem and ProvenanceItem alias serialization and CF output.

    Returns
    -------
    None
        This test does not return a value.
    """
    assert ProvenanceItem is RichProvenanceItem
    dt = datetime(2025, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    item = RichProvenanceItem(
        name="regrid",
        metadata={"method": "bilinear", "resolution": 0.25},
        dt=dt,
    )

    payload = json.loads(json.dumps(item.to_json()))
    assert payload == {
        "type": "rich",
        "name": "regrid",
        "datetime": "2025-06-01T00:00:00Z",
        "metadata": {"method": "bilinear", "resolution": 0.25},
    }

    restored = BaseProvenanceItem.from_json(payload)
    assert isinstance(restored, RichProvenanceItem)
    assert restored == item
    assert item.to_cf_string() == "[2025-06-01T00:00:00Z] regrid: method='bilinear', resolution=0.25"

    empty_item = RichProvenanceItem(name="noop", dt=dt)
    assert empty_item.to_cf_string() == "[2025-06-01T00:00:00Z] noop"


def test_function_call_provenance_item_roundtrip_and_compaction() -> None:
    """Verify FunctionCallProvenanceItem compacts non-primitives and round-trips.

    Returns
    -------
    None
        This test does not return a value.
    """
    dt = datetime(2025, 7, 10, 10, 15, 30, tzinfo=timezone.utc)
    arr = np.zeros((2, 3), dtype=np.float64)
    long_str = "x" * 200
    long_list = list(range(20))
    nested = {"a": {"b": {"c": _DummyArray()}}}

    item = FunctionCallProvenanceItem(
        module="earthkit.climate.indices",
        function="txx",
        args=[arr, long_str, _BrokenRepr()],
        kwargs={"freq": "MS", "items": long_list, "nested": nested},
        dt=dt,
    )

    assert item.name == "txx"
    assert item.args[0] == "<ndarray shape=(2, 3) dtype=float64>"
    assert item.args[1].endswith("...")
    assert len(item.args[1]) == 120
    assert item.args[2] == "<_BrokenRepr>"
    assert len(item.kwargs["items"]) == 11
    assert item.kwargs["items"][-1] == "... (+10 more)"
    assert item.kwargs["nested"]["a"]["b"]["c"] == "<_DummyArray shape=(4, 5) dtype=float32>"

    payload = json.loads(json.dumps(item.to_json()))
    restored = BaseProvenanceItem.from_json(payload)
    assert isinstance(restored, FunctionCallProvenanceItem)
    assert restored == item

    cf_line = item.to_cf_string()
    assert cf_line.startswith("[2025-07-10T10:15:30Z] txx: earthkit.climate.indices.txx(")
    assert "freq='MS'" in cf_line


def test_message_provenance_item_roundtrip_and_cf() -> None:
    """Verify MessageProvenanceItem JSON round-trip, CF output, and repr.

    Returns
    -------
    None
        This test does not return a value.
    """
    dt = datetime(2025, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    item = MessageProvenanceItem(name="bias_correction", message="Applied quantile mapping", dt=dt)

    payload = json.loads(json.dumps(item.to_json()))
    restored = BaseProvenanceItem.from_json(payload)
    assert isinstance(restored, MessageProvenanceItem)
    assert restored == item
    assert item.to_cf_string() == "[2025-12-31T23:59:59Z] bias_correction: Applied quantile mapping"
    assert "MessageProvenanceItem" in repr(item)


def test_from_json_unknown_type_and_equality() -> None:
    """Verify BaseProvenanceItem.from_json rejects unknown types and __eq__ checks type.

    Returns
    -------
    None
        This test does not return a value.
    """
    with pytest.raises(ValueError, match="Unknown provenance item type"):
        BaseProvenanceItem.from_json({"type": "nonexistent", "name": "x"})

    with pytest.raises(ValueError, match="Unknown provenance item type"):
        BaseProvenanceItem.from_json({"name": "x"})

    dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    msg = MessageProvenanceItem(name="op", message="ok", dt=dt)
    rich = RichProvenanceItem(name="op", metadata={"message": "ok"}, dt=dt)
    assert msg != rich
    assert msg != "not-an-item"
