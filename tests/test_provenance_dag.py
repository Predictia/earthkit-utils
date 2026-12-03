# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from datetime import datetime, timezone

import pytest

from earthkit.utils.provenance import (
    SCHEMA_VERSION,
    MessageProvenanceItem,
    ProvenanceGraph,
    ProvenanceNode,
    RichProvenanceItem,
)


def _msg(name: str, text: str, hour: int = 0) -> MessageProvenanceItem:
    """Create a timestamped MessageProvenanceItem helper for tests.

    Parameters
    ----------
    name : str
        Operation name.
    text : str
        Message text.
    hour : int, optional
        UTC hour of the timestamp on 2026-01-01.

    Returns
    -------
    MessageProvenanceItem
        Constructed provenance item.
    """
    return MessageProvenanceItem(
        name=name,
        message=text,
        dt=datetime(2026, 1, 1, hour, 0, 0, tzinfo=timezone.utc),
    )


def test_graph_linear_append_and_queries() -> None:
    """Verify linear append, roots, leaves, parents, children, and length.

    Returns
    -------
    None
        This test does not return a value.
    """
    graph = ProvenanceGraph()
    assert len(graph) == 0
    assert graph.roots() == []
    assert graph.leaves() == []

    n1 = graph.append(_msg("load", "Loaded ERA5", hour=1), node_id="n1")
    n2 = graph.append(_msg("crop", "Cropped Europe", hour=2), node_id="n2")

    assert len(graph) == 2
    assert "n1" in graph
    assert graph.get_node("n1") == n1
    assert graph.roots() == ["n1"]
    assert graph.leaves() == ["n2"]
    assert graph.parents("n2") == ["n1"]
    assert graph.children("n1") == ["n2"]
    assert graph.edges == [("n1", "n2")]
    assert "ProvenanceGraph(nodes=2, edges=1)" in repr(graph)


def test_graph_branching_and_diamond_merge() -> None:
    """Verify branching from one root and merging diamond graphs.

    Returns
    -------
    None
        This test does not return a value.
    """
    base = ProvenanceGraph()
    root = base.append(_msg("ingest", "Raw tasmax", hour=1), node_id="root")

    branch_a = base.copy()
    branch_a.append(_msg("branch_a", "Compute percentile", hour=2), node_id="a")

    branch_b = base.copy()
    branch_b.append(_msg("branch_b", "Mask ocean", hour=3), node_id="b")

    merged = branch_a.merge(
        branch_b,
        target_item=_msg("tx90p", "Combine branches", hour=4),
    )

    assert len(merged) == 4
    assert root.id in merged
    assert merged.roots() == ["root"]
    assert set(merged.children("root")) == {"a", "b"}
    leaves = merged.leaves()
    assert len(leaves) == 1
    assert set(merged.parents(leaves[0])) == {"a", "b"}

    ordered_names = [n.item.name for n in merged.topological_order()]
    assert ordered_names == ["ingest", "branch_a", "branch_b", "tx90p"]


def test_graph_acyclicity_enforcement() -> None:
    """Verify self-loops and multi-hop cycles raise ValueError.

    Returns
    -------
    None
        This test does not return a value.
    """
    graph = ProvenanceGraph()
    graph.add_node(_msg("a", "step a", hour=1), node_id="a")
    graph.add_node(_msg("b", "step b", hour=2), parents=["a"], node_id="b")
    graph.add_node(_msg("c", "step c", hour=3), parents=["b"], node_id="c")

    with pytest.raises(ValueError, match="self-loop"):
        graph.add_edge("a", "a")

    with pytest.raises(ValueError, match="cycle"):
        graph.add_edge("c", "a")

    with pytest.raises(ValueError, match="cycle"):
        graph.add_edge("b", "a")

    # Adding an already-existing edge is a safe no-op
    graph.add_edge("a", "b")
    assert graph.edges == [("a", "b"), ("b", "c")]


def test_graph_json_schema_roundtrip() -> None:
    """Verify versioned JSON schema serialization and deserialization.

    Returns
    -------
    None
        This test does not return a value.
    """
    graph = ProvenanceGraph()
    graph.add_node(RichProvenanceItem("source", {"dataset": "era5"}, dt=datetime(2026, 1, 1, tzinfo=timezone.utc)), node_id="n1")
    graph.add_node(_msg("regrid", "0.25 deg", hour=1), parents=["n1"], node_id="n2")

    payload = graph.to_dict()
    assert payload["schema_version"] == SCHEMA_VERSION == "1.0"
    assert len(payload["nodes"]) == 2
    assert payload["edges"] == [{"source": "n1", "target": "n2"}]

    raw = graph.to_json()
    restored = ProvenanceGraph.from_json(raw)
    assert restored == graph
    assert restored.topological_order() == graph.topological_order()


def test_graph_validation_errors() -> None:
    """Verify error handling for invalid nodes, edges, merges, and schema versions.

    Returns
    -------
    None
        This test does not return a value.
    """
    graph = ProvenanceGraph()
    node = ProvenanceNode(_msg("op", "ok"), node_id="dup")
    graph.add_node(node)

    with pytest.raises(ValueError, match="already exists"):
        graph.add_node(_msg("op2", "dup"), node_id="dup")

    with pytest.raises(ValueError, match="does not exist"):
        graph.add_node(_msg("child", "bad parent"), parents=["missing"])

    with pytest.raises(ValueError, match="Source node id"):
        graph.add_edge("missing", "dup")

    with pytest.raises(ValueError, match="Target node id"):
        graph.add_edge("dup", "missing")

    with pytest.raises(KeyError):
        graph.get_node("missing")

    with pytest.raises(KeyError):
        graph.parents("missing")

    with pytest.raises(KeyError):
        graph.children("missing")

    other = ProvenanceGraph()
    other.add_node(_msg("different", "conflict"), node_id="dup")
    with pytest.raises(ValueError, match="Conflicting items"):
        graph.merge(other)

    with pytest.raises(ValueError, match="Unsupported provenance schema version"):
        ProvenanceGraph.from_dict({"schema_version": "99.0", "nodes": [], "edges": []})
