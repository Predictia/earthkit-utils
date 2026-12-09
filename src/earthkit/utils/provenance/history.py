# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

from earthkit.utils.provenance.graph import ProvenanceGraph
from earthkit.utils.provenance.items import RawProvenanceItem


def generate_cf_history(
    graph: ProvenanceGraph,
    existing_history: str | None = None,
    *,
    newest_first: bool = False,
) -> str:
    """Generate a deterministic CF-2.6.2 compliant ``history`` string from a provenance DAG.

    Nodes are traversed in chronological topological order using
    :meth:`ProvenanceGraph.topological_order` and formatted via each item's
    :meth:`BaseProvenanceItem.to_cf_string`. Any non-empty lines from
    ``existing_history`` that are not already present in the graph are preserved
    ahead of the DAG entries.

    Parameters
    ----------
    graph : ProvenanceGraph
        Provenance DAG to linearize.
    existing_history : str | None, optional
        Pre-existing NetCDF ``history`` global attribute string to preserve.
    newest_first : bool, optional
        If ``True``, reverse the final line order so the most recent entry
        appears first. Defaults to ``False`` (chronological oldest-to-newest).

    Returns
    -------
    str
        Multi-line CF ``history`` attribute string, or ``""`` if empty.
    """
    ordered_nodes = graph.topological_order()
    dag_lines = [node.item.to_cf_string() for node in ordered_nodes]
    dag_line_set = set(dag_lines)

    legacy_lines: list[str] = []
    if existing_history:
        for raw_line in existing_history.splitlines():
            stripped = raw_line.strip()
            if stripped and stripped not in dag_line_set:
                legacy_lines.append(stripped)

    all_lines = legacy_lines + dag_lines
    if newest_first:
        all_lines = list(reversed(all_lines))
    return "\n".join(all_lines)


def graph_from_cf_history(history: str | None) -> ProvenanceGraph:
    """Construct a linear ``ProvenanceGraph`` from an existing CF ``history`` string.

    Each non-empty line in ``history`` is wrapped in a :class:`RawProvenanceItem`
    and chained sequentially.

    Parameters
    ----------
    history : str | None
        Existing CF ``history`` attribute string, or ``None``.

    Returns
    -------
    ProvenanceGraph
        Provenance DAG containing ``RawProvenanceItem`` nodes for each line.
    """
    graph = ProvenanceGraph()
    if not history:
        return graph

    for raw_line in history.splitlines():
        stripped = raw_line.strip()
        if stripped:
            graph.append(RawProvenanceItem(raw=stripped))

    return graph
