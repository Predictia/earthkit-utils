# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import heapq
import json
import uuid
from collections import deque
from collections.abc import Sequence
from typing import Any

from earthkit.utils.provenance.items import BaseProvenanceItem

SCHEMA_VERSION: str = "1.0"


class ProvenanceNode:
    """Node in a provenance DAG wrapping a ``BaseProvenanceItem`` with a unique ID.

    Parameters
    ----------
    item : BaseProvenanceItem
        Provenance item payload stored in this node.
    node_id : str | None, optional
        Unique identifier for the node. Defaults to a new UUID4 hex string.
    """

    def __init__(self, item: BaseProvenanceItem, node_id: str | None = None) -> None:
        self.id: str = node_id if node_id is not None else uuid.uuid4().hex
        self.item: BaseProvenanceItem = item

    def to_dict(self) -> dict[str, Any]:
        """Serialize this node to a JSON-compatible dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``id`` and serialized ``item``.
        """
        return {
            "id": self.id,
            "item": self.item.to_json(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenanceNode:
        """Deserialize a ``ProvenanceNode`` from a dictionary.

        Parameters
        ----------
        data : dict[str, Any]
            Serialized node dictionary produced by :meth:`to_dict`.

        Returns
        -------
        ProvenanceNode
            Reconstructed ``ProvenanceNode`` instance.
        """
        return cls(
            item=BaseProvenanceItem.from_json(data["item"]),
            node_id=str(data["id"]),
        )

    def __eq__(self, other: object) -> bool:
        """Check equality based on node ID and provenance item.

        Parameters
        ----------
        other : object
            Object to compare with.

        Returns
        -------
        bool
            ``True`` if ``other`` is a ``ProvenanceNode`` with equal ID and item.
        """
        if not isinstance(other, ProvenanceNode):
            return False
        return self.id == other.id and self.item == other.item

    def __repr__(self) -> str:
        """Return a developer-friendly string representation.

        Returns
        -------
        str
            Representation showing node ID and item.
        """
        return f"ProvenanceNode(id={self.id!r}, item={self.item!r})"


class ProvenanceGraph:
    """Directed Acyclic Graph (DAG) modeling data lineage and transformations."""

    schema_version: str = SCHEMA_VERSION

    def __init__(self) -> None:
        """Initialize an empty provenance DAG.

        Returns
        -------
        None
            This initializer does not return a value.
        """
        self._nodes: dict[str, ProvenanceNode] = {}
        self._outgoing: dict[str, list[str]] = {}
        self._incoming: dict[str, list[str]] = {}

    @property
    def nodes(self) -> list[ProvenanceNode]:
        """Return all nodes in insertion order.

        Returns
        -------
        list[ProvenanceNode]
            List of nodes in the graph.
        """
        return list(self._nodes.values())

    @property
    def edges(self) -> list[tuple[str, str]]:
        """Return all directed edges as ``(source_id, target_id)`` tuples.

        Returns
        -------
        list[tuple[str, str]]
            Directed edges in the graph.
        """
        result: list[tuple[str, str]] = []
        for source_id, targets in self._outgoing.items():
            for target_id in targets:
                result.append((source_id, target_id))
        return result

    def __len__(self) -> int:
        """Return the number of nodes in the graph.

        Returns
        -------
        int
            Node count.
        """
        return len(self._nodes)

    def __contains__(self, node_id: str) -> bool:
        """Return whether a node ID exists in the graph.

        Parameters
        ----------
        node_id : str
            Node identifier to check.

        Returns
        -------
        bool
            ``True`` if ``node_id`` is present in the graph.
        """
        return node_id in self._nodes

    def get_node(self, node_id: str) -> ProvenanceNode:
        """Retrieve a node by its identifier.

        Parameters
        ----------
        node_id : str
            Identifier of the node to retrieve.

        Returns
        -------
        ProvenanceNode
            The matching node.

        Raises
        ------
        KeyError
            If ``node_id`` does not exist in the graph.
        """
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node id: {node_id!r}")
        return self._nodes[node_id]

    def parents(self, node_id: str) -> list[str]:
        """Return the parent node IDs of a given node.

        Parameters
        ----------
        node_id : str
            Target node identifier.

        Returns
        -------
        list[str]
            List of incoming parent node IDs.
        """
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node id: {node_id!r}")
        return list(self._incoming[node_id])

    def children(self, node_id: str) -> list[str]:
        """Return the child node IDs of a given node.

        Parameters
        ----------
        node_id : str
            Source node identifier.

        Returns
        -------
        list[str]
            List of outgoing child node IDs.
        """
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node id: {node_id!r}")
        return list(self._outgoing[node_id])

    def roots(self) -> list[str]:
        """Return IDs of nodes with no incoming edges.

        Returns
        -------
        list[str]
            Root node IDs in insertion order.
        """
        return [nid for nid, inc in self._incoming.items() if not inc]

    def leaves(self) -> list[str]:
        """Return IDs of nodes with no outgoing edges.

        Returns
        -------
        list[str]
            Leaf node IDs in insertion order.
        """
        return [nid for nid, out in self._outgoing.items() if not out]

    def add_node(
        self,
        item_or_node: BaseProvenanceItem | ProvenanceNode,
        *,
        parents: Sequence[str] | None = None,
        node_id: str | None = None,
    ) -> ProvenanceNode:
        """Add a node to the graph and optionally connect it from parent nodes.

        Parameters
        ----------
        item_or_node : BaseProvenanceItem | ProvenanceNode
            Provenance item or pre-constructed ``ProvenanceNode`` to insert.
        parents : Sequence[str] | None, optional
            Parent node IDs that should have directed edges to the new node.
        node_id : str | None, optional
            Explicit node ID when passing a ``BaseProvenanceItem``.

        Returns
        -------
        ProvenanceNode
            The inserted ``ProvenanceNode``.

        Raises
        ------
        ValueError
            If the node ID already exists in the graph or a parent ID is invalid.
        """
        if isinstance(item_or_node, ProvenanceNode):
            node = item_or_node
        else:
            node = ProvenanceNode(item=item_or_node, node_id=node_id)

        if node.id in self._nodes:
            raise ValueError(f"Node with id {node.id!r} already exists in the graph")

        parent_ids = list(parents or ())
        for pid in parent_ids:
            if pid not in self._nodes:
                raise ValueError(f"Parent node id {pid!r} does not exist in the graph")

        self._nodes[node.id] = node
        self._outgoing[node.id] = []
        self._incoming[node.id] = []

        for pid in parent_ids:
            self.add_edge(pid, node.id)

        return node

    def append(self, item: BaseProvenanceItem, *, node_id: str | None = None) -> ProvenanceNode:
        """Append a new provenance item connected from all current leaf nodes.

        Parameters
        ----------
        item : BaseProvenanceItem
            Provenance item to append.
        node_id : str | None, optional
            Optional explicit node identifier.

        Returns
        -------
        ProvenanceNode
            The newly appended node.
        """
        current_leaves = self.leaves()
        return self.add_node(item, parents=current_leaves, node_id=node_id)

    def add_edge(self, source_id: str, target_id: str) -> None:
        """Add a directed edge ``source_id -> target_id`` while enforcing acyclicity.

        Parameters
        ----------
        source_id : str
            Identifier of the parent (source) node.
        target_id : str
            Identifier of the child (target) node.

        Returns
        -------
        None
            This method does not return a value.

        Raises
        ------
        ValueError
            If either node is missing or adding the edge would introduce a cycle.
        """
        if source_id not in self._nodes:
            raise ValueError(f"Source node id {source_id!r} does not exist in the graph")
        if target_id not in self._nodes:
            raise ValueError(f"Target node id {target_id!r} does not exist in the graph")
        if source_id == target_id:
            raise ValueError(f"Cannot add self-loop on node {source_id!r}")

        if target_id in self._outgoing[source_id]:
            return

        if self._is_reachable(target_id, source_id):
            raise ValueError(f"Adding edge {source_id!r} -> {target_id!r} would create a cycle")

        self._outgoing[source_id].append(target_id)
        self._incoming[target_id].append(source_id)

    def _is_reachable(self, start_id: str, goal_id: str) -> bool:
        """Check whether ``goal_id`` is reachable from ``start_id`` via directed edges.

        Parameters
        ----------
        start_id : str
            Starting node identifier.
        goal_id : str
            Target node identifier.

        Returns
        -------
        bool
            ``True`` if a directed path exists from ``start_id`` to ``goal_id``.
        """
        visited: set[str] = set()
        queue: deque[str] = deque([start_id])
        while queue:
            current = queue.popleft()
            if current == goal_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            for nxt in self._outgoing[current]:
                if nxt not in visited:
                    queue.append(nxt)
        return False

    def copy(self) -> ProvenanceGraph:
        """Create a deep structural copy of this graph.

        Returns
        -------
        ProvenanceGraph
            Copied ``ProvenanceGraph`` instance.
        """
        return ProvenanceGraph.from_dict(self.to_dict())

    def merge(
        self,
        *others: ProvenanceGraph,
        target_item: BaseProvenanceItem | None = None,
    ) -> ProvenanceGraph:
        """Merge this graph with one or more other graphs into a new DAG.

        Shared nodes with identical IDs and items (for example, from an earlier
        branching point) are deduplicated cleanly. If ``target_item`` is provided,
        a new node is appended with incoming edges from the leaves of all merged
        graphs.

        Parameters
        ----------
        *others : ProvenanceGraph
            Additional provenance graphs to merge with ``self``.
        target_item : BaseProvenanceItem | None, optional
            Optional provenance item representing the merging operation itself.

        Returns
        -------
        ProvenanceGraph
            New merged ``ProvenanceGraph`` instance.

        Raises
        ------
        ValueError
            If two graphs contain different items under the same node ID or if
            the merged edges form a cycle.
        """
        merged = ProvenanceGraph()
        all_graphs = (self, *others)
        leaf_ids: list[str] = []

        for graph in all_graphs:
            for node in graph.nodes:
                if node.id in merged:
                    existing = merged.get_node(node.id)
                    if existing.item != node.item:
                        raise ValueError(f"Conflicting items for node id {node.id!r} during merge")
                else:
                    merged.add_node(BaseProvenanceItem.from_json(node.item.to_json()), node_id=node.id)

        for graph in all_graphs:
            for src, dst in graph.edges:
                merged.add_edge(src, dst)
            for lid in graph.leaves():
                if lid not in leaf_ids:
                    leaf_ids.append(lid)

        if target_item is not None:
            merged.add_node(target_item, parents=leaf_ids)

        return merged

    def topological_order(self) -> list[ProvenanceNode]:
        """Return nodes in deterministic chronological topological order.

        Uses Kahn's algorithm, breaking ties by node ``datetime`` and insertion
        order.

        Returns
        -------
        list[ProvenanceNode]
            Nodes ordered such that every parent precedes its children.
        """
        in_degree: dict[str, int] = {nid: len(inc) for nid, inc in self._incoming.items()}
        order_index: dict[str, int] = {nid: idx for idx, nid in enumerate(self._nodes)}

        heap: list[tuple[float, int, str]] = []
        for nid, deg in in_degree.items():
            if deg == 0:
                dt_ts = self._nodes[nid].item.datetime.timestamp()
                heapq.heappush(heap, (dt_ts, order_index[nid], nid))

        ordered: list[ProvenanceNode] = []
        while heap:
            _, _, nid = heapq.heappop(heap)
            ordered.append(self._nodes[nid])
            for child_id in self._outgoing[nid]:
                in_degree[child_id] -= 1
                if in_degree[child_id] == 0:
                    dt_ts = self._nodes[child_id].item.datetime.timestamp()
                    heapq.heappush(heap, (dt_ts, order_index[child_id], child_id))

        return ordered

    def to_cf_history(
        self,
        existing_history: str | None = None,
        *,
        newest_first: bool = False,
    ) -> str:
        """Generate a linear CF-2.6.2 compliant ``history`` string from this DAG.

        Parameters
        ----------
        existing_history : str | None, optional
            Pre-existing ``history`` attribute string whose legacy lines should
            be preserved if not already present in the graph.
        newest_first : bool, optional
            If ``True``, order lines from newest to oldest. Defaults to ``False``.

        Returns
        -------
        str
            Multi-line CF ``history`` string.
        """
        from earthkit.utils.provenance.history import generate_cf_history

        return generate_cf_history(self, existing_history=existing_history, newest_first=newest_first)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this DAG using the versioned provenance JSON schema.

        Returns
        -------
        dict[str, Any]
            Dictionary matching ``{"schema_version": "1.0", "nodes": [...], "edges": [...]}``.
        """
        return {
            "schema_version": self.schema_version,
            "nodes": [node.to_dict() for node in self._nodes.values()],
            "edges": [{"source": src, "target": dst} for src, dst in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenanceGraph:
        """Deserialize a ``ProvenanceGraph`` from a versioned schema dictionary.

        Parameters
        ----------
        data : dict[str, Any]
            Serialized graph dictionary produced by :meth:`to_dict`.

        Returns
        -------
        ProvenanceGraph
            Reconstructed ``ProvenanceGraph`` instance.

        Raises
        ------
        ValueError
            If ``schema_version`` is missing/unsupported or the graph contains a cycle.
        """
        version = data.get("schema_version")
        if version != cls.schema_version:
            raise ValueError(f"Unsupported provenance schema version: {version!r}")

        graph = cls()
        for node_data in data.get("nodes", []):
            node = ProvenanceNode.from_dict(node_data)
            graph.add_node(node)

        for edge_data in data.get("edges", []):
            graph.add_edge(str(edge_data["source"]), str(edge_data["target"]))

        return graph

    def to_json(self) -> str:
        """Serialize this DAG to a JSON string.

        Returns
        -------
        str
            JSON string representation of the versioned DAG schema.
        """
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, raw: str) -> ProvenanceGraph:
        """Deserialize a ``ProvenanceGraph`` from a JSON string.

        Parameters
        ----------
        raw : str
            JSON string produced by :meth:`to_json`.

        Returns
        -------
        ProvenanceGraph
            Reconstructed ``ProvenanceGraph`` instance.
        """
        return cls.from_dict(json.loads(raw))

    def __eq__(self, other: object) -> bool:
        """Check equality based on serialized schema dictionaries.

        Parameters
        ----------
        other : object
            Object to compare with.

        Returns
        -------
        bool
            ``True`` if ``other`` is a ``ProvenanceGraph`` with identical nodes and edges.
        """
        if not isinstance(other, ProvenanceGraph):
            return False
        return self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        """Return a developer-friendly string representation.

        Returns
        -------
        str
            Summary showing node and edge counts.
        """
        return f"ProvenanceGraph(nodes={len(self._nodes)}, edges={len(self.edges)})"
