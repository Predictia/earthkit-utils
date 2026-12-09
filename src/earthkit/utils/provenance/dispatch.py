# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any

from earthkit.utils.config import is_provenance_enabled
from earthkit.utils.provenance.graph import ProvenanceGraph
from earthkit.utils.provenance.history import graph_from_cf_history
from earthkit.utils.provenance.items import BaseProvenanceItem

PROVENANCE_ATTR: str = "earthkit_provenance"


@dataclass(frozen=True)
class ProvenanceAdapter:
    """Adapter callbacks for reading, writing, and clearing provenance on an object type.

    Parameters
    ----------
    predicate : Callable[[Any], bool]
        Predicate returning ``True`` when the adapter handles a given object.
    get_graph : Callable[[Any], ProvenanceGraph | None]
        Extracts the ``ProvenanceGraph`` from the object, or ``None`` if absent.
    set_graph : Callable[[Any, ProvenanceGraph], Any]
        Stores the ``ProvenanceGraph`` on the object and returns the updated object.
    clear_graph : Callable[[Any], Any]
        Removes provenance metadata from the object and returns it.
    """

    predicate: Callable[[Any], bool]
    get_graph: Callable[[Any], ProvenanceGraph | None]
    set_graph: Callable[[Any, ProvenanceGraph], Any]
    clear_graph: Callable[[Any], Any]


_ADAPTERS: list[ProvenanceAdapter] = []


def register_provenance_adapter(
    predicate: Callable[[Any], bool],
    get_graph: Callable[[Any], ProvenanceGraph | None],
    set_graph: Callable[[Any, ProvenanceGraph], Any],
    clear_graph: Callable[[Any], Any],
) -> None:
    """Register a custom provenance adapter for a data structure type.

    Custom adapters are checked before built-in adapters so downstream packages
    (such as ``earthkit-data``) can plug in native ``Field`` and ``FieldList``
    handlers without introducing circular dependencies.

    Parameters
    ----------
    predicate : Callable[[Any], bool]
        Function returning ``True`` for objects handled by this adapter.
    get_graph : Callable[[Any], ProvenanceGraph | None]
        Callback returning the object's ``ProvenanceGraph`` or ``None``.
    set_graph : Callable[[Any, ProvenanceGraph], Any]
        Callback storing a ``ProvenanceGraph`` on the object.
    clear_graph : Callable[[Any], Any]
        Callback clearing provenance metadata from the object.

    Returns
    -------
    None
        This function does not return a value.
    """
    _ADAPTERS.insert(
        0,
        ProvenanceAdapter(
            predicate=predicate,
            get_graph=get_graph,
            set_graph=set_graph,
            clear_graph=clear_graph,
        ),
    )


def _is_xarray_object(obj: Any) -> bool:
    """Return whether an object is an xarray Dataset or DataArray without importing xarray.

    Parameters
    ----------
    obj : Any
        Object to inspect.

    Returns
    -------
    bool
        ``True`` if ``obj`` belongs to ``xarray`` and exposes a mutable ``attrs`` mapping.
    """
    module = getattr(type(obj), "__module__", "")
    return module.startswith("xarray.") and isinstance(getattr(obj, "attrs", None), MutableMapping)


def _get_xarray_graph(obj: Any) -> ProvenanceGraph | None:
    """Extract a ``ProvenanceGraph`` from an xarray object's ``attrs``.

    Parameters
    ----------
    obj : Any
        Xarray ``Dataset`` or ``DataArray``.

    Returns
    -------
    ProvenanceGraph | None
        Extracted provenance graph, or ``None`` if no provenance is present.
    """
    raw = obj.attrs.get(PROVENANCE_ATTR)
    if isinstance(raw, ProvenanceGraph):
        return raw.copy()
    if isinstance(raw, str):
        return ProvenanceGraph.from_json(raw)
    if isinstance(raw, dict):
        return ProvenanceGraph.from_dict(raw)

    existing_history = obj.attrs.get("history")
    if isinstance(existing_history, str) and existing_history.strip():
        return graph_from_cf_history(existing_history)
    return None


def _set_xarray_graph(obj: Any, graph: ProvenanceGraph) -> Any:
    """Store a ``ProvenanceGraph`` and updated CF ``history`` on an xarray object.

    Parameters
    ----------
    obj : Any
        Xarray ``Dataset`` or ``DataArray``.
    graph : ProvenanceGraph
        Provenance graph to store.

    Returns
    -------
    Any
        The updated xarray object.
    """
    obj.attrs[PROVENANCE_ATTR] = graph.to_json()
    existing_history = obj.attrs.get("history")
    cf_history = graph.to_cf_history(
        existing_history=existing_history if isinstance(existing_history, str) else None
    )
    if cf_history:
        obj.attrs["history"] = cf_history
    return obj


def _clear_xarray_graph(obj: Any) -> Any:
    """Remove earthkit provenance metadata from an xarray object.

    Parameters
    ----------
    obj : Any
        Xarray ``Dataset`` or ``DataArray``.

    Returns
    -------
    Any
        The xarray object with provenance attributes removed.
    """
    obj.attrs.pop(PROVENANCE_ATTR, None)
    return obj


def _has_provenance_attr(obj: Any) -> bool:
    """Return whether an object exposes a ``_provenance`` attribute or ``provenance`` slot.

    Parameters
    ----------
    obj : Any
        Object to inspect.

    Returns
    -------
    bool
        ``True`` if the object stores provenance in ``_provenance``.
    """
    return hasattr(obj, "_provenance")


def _get_attr_graph(obj: Any) -> ProvenanceGraph | None:
    """Read a ``ProvenanceGraph`` from ``obj._provenance``.

    Parameters
    ----------
    obj : Any
        Provenance-capable object (for example ``Field`` or ``FieldList``).

    Returns
    -------
    ProvenanceGraph | None
        Copy of the stored graph, or ``None`` if unset.
    """
    graph = getattr(obj, "_provenance", None)
    if isinstance(graph, ProvenanceGraph):
        return graph.copy()
    return None


def _set_attr_graph(obj: Any, graph: ProvenanceGraph) -> Any:
    """Write a ``ProvenanceGraph`` onto ``obj._provenance``.

    Parameters
    ----------
    obj : Any
        Provenance-capable object.
    graph : ProvenanceGraph
        Provenance graph to assign.

    Returns
    -------
    Any
        The updated object.
    """
    obj._provenance = graph
    return obj


def _clear_attr_graph(obj: Any) -> Any:
    """Reset ``obj._provenance`` to ``None``.

    Parameters
    ----------
    obj : Any
        Provenance-capable object.

    Returns
    -------
    Any
        The updated object.
    """
    obj._provenance = None
    return obj


def _find_adapter(obj: Any) -> ProvenanceAdapter | None:
    """Locate the first registered or built-in adapter matching ``obj``.

    Parameters
    ----------
    obj : Any
        Target object.

    Returns
    -------
    ProvenanceAdapter | None
        Matching adapter, or ``None`` if ``obj`` is unsupported.
    """
    for adapter in _ADAPTERS:
        if adapter.predicate(obj):
            return adapter
    if _is_xarray_object(obj):
        return ProvenanceAdapter(
            predicate=_is_xarray_object,
            get_graph=_get_xarray_graph,
            set_graph=_set_xarray_graph,
            clear_graph=_clear_xarray_graph,
        )
    if _has_provenance_attr(obj):
        return ProvenanceAdapter(
            predicate=_has_provenance_attr,
            get_graph=_get_attr_graph,
            set_graph=_set_attr_graph,
            clear_graph=_clear_attr_graph,
        )
    return None


def get_provenance(obj: Any) -> ProvenanceGraph | None:
    """Retrieve the ``ProvenanceGraph`` attached to ``obj``, if any.

    Parameters
    ----------
    obj : Any
        Data object to inspect.

    Returns
    -------
    ProvenanceGraph | None
        Attached provenance graph, or ``None`` if absent or unsupported.
    """
    adapter = _find_adapter(obj)
    if adapter is None:
        return None
    return adapter.get_graph(obj)


def append_to_provenance(obj: Any, item: BaseProvenanceItem) -> Any:
    """Append a provenance item to ``obj`` if provenance tracking is enabled.

    Exits immediately when ``track-provenance`` is ``False`` and passes
    unsupported types (such as raw NumPy arrays) through unchanged.

    Parameters
    ----------
    obj : Any
        Target object to annotate.
    item : BaseProvenanceItem
        Provenance item to append as a new leaf node.

    Returns
    -------
    Any
        Updated object (or ``obj`` unchanged if disabled or unsupported).
    """
    if not is_provenance_enabled():
        return obj

    adapter = _find_adapter(obj)
    if adapter is None:
        return obj

    graph = adapter.get_graph(obj)
    if graph is None:
        graph = ProvenanceGraph()
    graph.append(item)
    return adapter.set_graph(obj, graph)


def merge_provenance(
    target: Any,
    sources: Sequence[Any],
    *,
    target_item: BaseProvenanceItem | None = None,
) -> Any:
    """Merge provenance graphs from multiple input sources onto ``target``.

    Exits immediately when ``track-provenance`` is ``False``. If ``target_item``
    is provided, it is added as a joint child node of all merged source leaves.

    Parameters
    ----------
    target : Any
        Output object that receives the merged provenance graph.
    sources : Sequence[Any]
        Input objects whose provenance graphs should be combined.
    target_item : BaseProvenanceItem | None, optional
        Optional provenance item describing the operation that produced ``target``.

    Returns
    -------
    Any
        ``target`` updated with the merged provenance graph (or unchanged if
        disabled or unsupported).
    """
    if not is_provenance_enabled():
        return target

    adapter = _find_adapter(target)
    if adapter is None:
        return target

    source_graphs: list[ProvenanceGraph] = []
    for src in sources:
        src_graph = get_provenance(src)
        if src_graph is not None and len(src_graph) > 0:
            source_graphs.append(src_graph)

    if not source_graphs:
        if target_item is not None:
            return append_to_provenance(target, target_item)
        return target

    if len(source_graphs) == 1:
        merged = source_graphs[0].copy()
        if target_item is not None:
            merged.append(target_item)
    else:
        merged = source_graphs[0].merge(*source_graphs[1:], target_item=target_item)

    return adapter.set_graph(target, merged)


def clear_provenance(obj: Any) -> Any:
    """Reset provenance records on ``obj`` if supported.

    Parameters
    ----------
    obj : Any
        Object whose provenance metadata should be cleared.

    Returns
    -------
    Any
        ``obj`` with provenance records cleared (or unchanged if unsupported).
    """
    adapter = _find_adapter(obj)
    if adapter is None:
        return obj
    return adapter.clear_graph(obj)
