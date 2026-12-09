# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from datetime import datetime, timezone

from earthkit.utils.provenance import (
    FunctionCallProvenanceItem,
    MessageProvenanceItem,
    ProvenanceGraph,
    RawProvenanceItem,
    generate_cf_history,
    graph_from_cf_history,
)


def _dt(hour: int) -> datetime:
    """Create a UTC datetime helper for 2026-01-01 at the given hour.

    Parameters
    ----------
    hour : int
        UTC hour of the day.

    Returns
    -------
    datetime
        Timezone-aware UTC datetime.
    """
    return datetime(2026, 1, 1, hour, 0, 0, tzinfo=timezone.utc)


def test_empty_graph_cf_history() -> None:
    """Verify an empty graph produces an empty CF history string.

    Returns
    -------
    None
        This test does not return a value.
    """
    graph = ProvenanceGraph()
    assert graph.to_cf_history() == ""
    assert generate_cf_history(graph) == ""


def test_branched_and_merged_dag_cf_history() -> None:
    """Verify deterministic chronological CF history across branched and merged DAGs.

    Returns
    -------
    None
        This test does not return a value.
    """
    base = ProvenanceGraph()
    base.append(MessageProvenanceItem("ingest", "Loaded ERA5 tasmax", dt=_dt(1)), node_id="root")

    branch_a = base.copy()
    branch_a.append(
        FunctionCallProvenanceItem(
            module="earthkit.climate",
            function="percentile",
            kwargs={"q": 90},
            dt=_dt(3),
        ),
        node_id="a",
    )

    branch_b = base.copy()
    branch_b.append(MessageProvenanceItem("mask", "Applied land-sea mask", dt=_dt(2)), node_id="b")

    merged = branch_a.merge(
        branch_b,
        target_item=MessageProvenanceItem("tx90p", "Computed TX90p index", dt=_dt(4)),
    )

    history = merged.to_cf_history()
    lines = history.splitlines()
    assert lines == [
        "[2026-01-01T01:00:00Z] ingest: Loaded ERA5 tasmax",
        "[2026-01-01T02:00:00Z] mask: Applied land-sea mask",
        "[2026-01-01T03:00:00Z] percentile: earthkit.climate.percentile(q=90)",
        "[2026-01-01T04:00:00Z] tx90p: Computed TX90p index",
    ]

    reversed_lines = merged.to_cf_history(newest_first=True).splitlines()
    assert reversed_lines == list(reversed(lines))


def test_existing_legacy_history_preservation_and_deduplication() -> None:
    """Verify legacy NetCDF history lines are preserved and not duplicated.

    Returns
    -------
    None
        This test does not return a value.
    """
    legacy = (
        "2024-05-01T00:00:00Z: cdo sellonlatbox,-10,10,35,45 in.nc out.nc\n"
        "\n"
        "2024-05-02T00:00:00Z: ncks -v tasmax out.nc sub.nc\n"
    )

    graph = ProvenanceGraph()
    graph.append(MessageProvenanceItem("regrid", "Regridded to 0.25 deg", dt=_dt(1)))

    combined = graph.to_cf_history(existing_history=legacy)
    assert combined.splitlines() == [
        "2024-05-01T00:00:00Z: cdo sellonlatbox,-10,10,35,45 in.nc out.nc",
        "2024-05-02T00:00:00Z: ncks -v tasmax out.nc sub.nc",
        "[2026-01-01T01:00:00Z] regrid: Regridded to 0.25 deg",
    ]

    # When legacy lines are already ingested into the graph, they are not duplicated
    ingested = graph_from_cf_history(legacy)
    assert len(ingested) == 2
    assert all(isinstance(n.item, RawProvenanceItem) for n in ingested.nodes)
    ingested.append(MessageProvenanceItem("regrid", "Regridded to 0.25 deg", dt=_dt(1)))
    assert ingested.to_cf_history(existing_history=legacy) == combined


def test_graph_from_cf_history_empty() -> None:
    """Verify graph_from_cf_history handles None and blank strings.

    Returns
    -------
    None
        This test does not return a value.
    """
    assert len(graph_from_cf_history(None)) == 0
    assert len(graph_from_cf_history("   \n\n  ")) == 0
