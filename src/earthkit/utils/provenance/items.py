# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import abc
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, ClassVar

_ITEM_REGISTRY: dict[str, type[BaseProvenanceItem]] = {}


def _utc_now() -> datetime:
    """Return the current UTC datetime.

    Returns
    -------
    datetime
        Current timezone-aware UTC datetime.
    """
    return datetime.now(timezone.utc)


def _normalize_utc(dt: datetime | None) -> datetime:
    """Normalize a datetime to timezone-aware UTC.

    Naive datetimes are assumed to represent UTC.

    Parameters
    ----------
    dt : datetime | None
        Datetime to normalize, or ``None`` for the current UTC time.

    Returns
    -------
    datetime
        Timezone-aware UTC datetime.
    """
    if dt is None:
        return _utc_now()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_iso_utc(dt: datetime) -> str:
    """Format a datetime as an ISO 8601 UTC string ending in ``Z``.

    Parameters
    ----------
    dt : datetime
        Datetime to format.

    Returns
    -------
    str
        ISO 8601 formatted UTC timestamp.
    """
    return _normalize_utc(dt).isoformat().replace("+00:00", "Z")


def _parse_iso_utc(value: str) -> datetime:
    """Parse an ISO 8601 timestamp string into a UTC datetime.

    Parameters
    ----------
    value : str
        ISO 8601 timestamp string.

    Returns
    -------
    datetime
        Parsed timezone-aware UTC datetime.
    """
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return _normalize_utc(datetime.fromisoformat(value))


def _compact_value(value: Any, *, max_str_len: int = 120, max_items: int = 10, _depth: int = 0) -> Any:
    """Convert an arbitrary Python object into a compact JSON-serializable representation.

    Primitives (``None``, ``bool``, ``int``, ``float``, ``str``) are preserved
    (with long strings truncated). Sequences and mappings are recursively
    compacted up to a bounded depth and item count. Non-primitive objects are
    converted to a concise string summary.

    Parameters
    ----------
    value : Any
        Object to convert into a compact JSON-serializable value.
    max_str_len : int, optional
        Maximum length for string representations before truncation.
    max_items : int, optional
        Maximum number of elements retained in sequences or mappings.
    _depth : int, optional
        Internal recursion depth counter.

    Returns
    -------
    Any
        Compact JSON-serializable representation of ``value``.
    """
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) > max_str_len:
            return value[: max_str_len - 3] + "..."
        return value
    if _depth >= 3:
        return _summarize_object(value, max_str_len=max_str_len)
    if isinstance(value, Mapping):
        items = list(value.items())
        compacted: dict[str, Any] = {
            str(k): _compact_value(v, max_str_len=max_str_len, max_items=max_items, _depth=_depth + 1)
            for k, v in items[:max_items]
        }
        if len(items) > max_items:
            compacted["..."] = f"+{len(items) - max_items} more"
        return compacted
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        compacted_list = [
            _compact_value(v, max_str_len=max_str_len, max_items=max_items, _depth=_depth + 1)
            for v in value[:max_items]
        ]
        if len(value) > max_items:
            compacted_list.append(f"... (+{len(value) - max_items} more)")
        return compacted_list
    return _summarize_object(value, max_str_len=max_str_len)


def _summarize_object(value: Any, *, max_str_len: int = 120) -> str:
    """Create a concise string summary for a non-primitive object.

    Parameters
    ----------
    value : Any
        Object to summarize.
    max_str_len : int, optional
        Maximum length of the returned string.

    Returns
    -------
    str
        Compact string representation of ``value``.
    """
    type_name = type(value).__name__
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    if shape is not None:
        summary = f"<{type_name} shape={shape}" + (f" dtype={dtype}" if dtype is not None else "") + ">"
    else:
        try:
            text = repr(value)
        except Exception:
            text = f"<{type_name}>"
        summary = text if len(text) <= max_str_len else f"<{type_name}>"
    if len(summary) > max_str_len:
        return summary[: max_str_len - 3] + "..."
    return summary


def register_provenance_item(cls: type[BaseProvenanceItem]) -> type[BaseProvenanceItem]:
    """Register a concrete ``BaseProvenanceItem`` subclass for JSON deserialization.

    Parameters
    ----------
    cls : type[BaseProvenanceItem]
        Concrete provenance item class defining a unique ``item_type`` attribute.

    Returns
    -------
    type[BaseProvenanceItem]
        The registered class unchanged.
    """
    _ITEM_REGISTRY[cls.item_type] = cls
    return cls


class BaseProvenanceItem(abc.ABC):
    """Abstract base class for all provenance nodes.

    Parameters
    ----------
    name : str
        Name of the operation or provenance event.
    dt : datetime | None, optional
        UTC timestamp of the event. Defaults to the current UTC time.
    """

    item_type: ClassVar[str] = "base"

    def __init__(self, name: str, dt: datetime | None = None) -> None:
        self.name: str = name
        self.datetime: datetime = _normalize_utc(dt)

    @abc.abstractmethod
    def to_json(self) -> dict[str, Any]:
        """Serialize this provenance item to a JSON-compatible dictionary.

        Returns
        -------
        dict[str, Any]
            Serialized representation including ``type``, ``name``, and ``datetime``.
        """
        raise NotImplementedError

    @classmethod
    @abc.abstractmethod
    def from_json(cls, data: dict[str, Any]) -> BaseProvenanceItem:
        """Deserialize a provenance item from a JSON-compatible dictionary.

        When called directly on ``BaseProvenanceItem``, dispatches to the
        registered subclass matching ``data["type"]``.

        Parameters
        ----------
        data : dict[str, Any]
            Serialized provenance item dictionary.

        Returns
        -------
        BaseProvenanceItem
            Deserialized provenance item instance.

        Raises
        ------
        ValueError
            If ``data["type"]`` is missing or unknown.
        """
        if cls is BaseProvenanceItem:
            item_type = data.get("type")
            if not isinstance(item_type, str) or item_type not in _ITEM_REGISTRY:
                raise ValueError(f"Unknown provenance item type: {item_type!r}")
            return _ITEM_REGISTRY[item_type].from_json(data)
        raise NotImplementedError

    @abc.abstractmethod
    def to_cf_string(self) -> str:
        """Format this provenance item as a CF-compliant history line.

        Returns
        -------
        str
            String formatted as ``"[ISO_DATETIME] operation_name: details"``.
        """
        raise NotImplementedError

    def _base_json(self) -> dict[str, Any]:
        """Return common base fields for JSON serialization.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``type``, ``name``, and ``datetime``.
        """
        return {
            "type": self.item_type,
            "name": self.name,
            "datetime": _format_iso_utc(self.datetime),
        }

    def __eq__(self, other: object) -> bool:
        """Check equality based on serialized JSON representation.

        Parameters
        ----------
        other : object
            Object to compare with.

        Returns
        -------
        bool
            ``True`` if ``other`` is of the same class and has identical JSON data.
        """
        if type(self) is not type(other):
            return False
        assert isinstance(other, BaseProvenanceItem)
        return self.to_json() == other.to_json()

    def __repr__(self) -> str:
        """Return a developer-friendly string representation.

        Returns
        -------
        str
            Representation showing class name, item name, and ISO timestamp.
        """
        return f"{type(self).__name__}(name={self.name!r}, datetime={_format_iso_utc(self.datetime)!r})"


@register_provenance_item
class RawProvenanceItem(BaseProvenanceItem):
    """Wrapper for legacy, unparsed history strings.

    Parameters
    ----------
    raw : str
        Unparsed legacy history entry (for example from a NetCDF global attribute).
    name : str, optional
        Operation label for this entry. Defaults to ``"raw"``.
    dt : datetime | None, optional
        UTC timestamp of the entry. Defaults to the current UTC time.
    """

    item_type: ClassVar[str] = "raw"

    def __init__(self, raw: str, name: str = "raw", dt: datetime | None = None) -> None:
        super().__init__(name=name, dt=dt)
        self.raw: str = raw

    def to_json(self) -> dict[str, Any]:
        """Serialize this raw provenance item to JSON.

        Returns
        -------
        dict[str, Any]
            JSON-compatible dictionary with ``raw`` string preserved.
        """
        payload = self._base_json()
        payload["raw"] = self.raw
        return payload

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RawProvenanceItem:
        """Deserialize a ``RawProvenanceItem`` from JSON.

        Parameters
        ----------
        data : dict[str, Any]
            Serialized dictionary produced by :meth:`to_json`.

        Returns
        -------
        RawProvenanceItem
            Reconstructed ``RawProvenanceItem`` instance.
        """
        return cls(
            raw=str(data["raw"]),
            name=str(data.get("name", "raw")),
            dt=_parse_iso_utc(str(data["datetime"])) if "datetime" in data else None,
        )

    def to_cf_string(self) -> str:
        """Return the legacy history string.

        Returns
        -------
        str
            The original unparsed history entry.
        """
        return self.raw


@register_provenance_item
class RichProvenanceItem(BaseProvenanceItem):
    """Provenance item recording an operation with arbitrary key-value metadata.

    Parameters
    ----------
    name : str
        Name of the operation.
    metadata : Mapping[str, Any] | None, optional
        Arbitrary key-value metadata describing the operation.
    dt : datetime | None, optional
        UTC timestamp of the event. Defaults to the current UTC time.
    """

    item_type: ClassVar[str] = "rich"

    def __init__(
        self,
        name: str,
        metadata: Mapping[str, Any] | None = None,
        dt: datetime | None = None,
    ) -> None:
        super().__init__(name=name, dt=dt)
        self.metadata: dict[str, Any] = _compact_value(dict(metadata)) if metadata else {}

    def to_json(self) -> dict[str, Any]:
        """Serialize this rich provenance item to JSON.

        Returns
        -------
        dict[str, Any]
            JSON-compatible dictionary containing ``metadata``.
        """
        payload = self._base_json()
        payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RichProvenanceItem:
        """Deserialize a ``RichProvenanceItem`` from JSON.

        Parameters
        ----------
        data : dict[str, Any]
            Serialized dictionary produced by :meth:`to_json`.

        Returns
        -------
        RichProvenanceItem
            Reconstructed ``RichProvenanceItem`` instance.
        """
        instance = cls(
            name=str(data["name"]),
            metadata=None,
            dt=_parse_iso_utc(str(data["datetime"])) if "datetime" in data else None,
        )
        instance.metadata = dict(data.get("metadata") or {})
        return instance

    def to_cf_string(self) -> str:
        """Format this rich provenance item as a CF-compliant history line.

        Returns
        -------
        str
            String formatted as ``"[ISO_DATETIME] name: key=value, ..."``.
        """
        ts = _format_iso_utc(self.datetime)
        if not self.metadata:
            return f"[{ts}] {self.name}"
        details = ", ".join(f"{k}={v!r}" for k, v in self.metadata.items())
        return f"[{ts}] {self.name}: {details}"


ProvenanceItem = RichProvenanceItem


@register_provenance_item
class FunctionCallProvenanceItem(BaseProvenanceItem):
    """Provenance item capturing a Python function call and its arguments.

    Parameters
    ----------
    module : str
        Fully qualified module name where the function is defined.
    function : str
        Name of the invoked function.
    args : Sequence[Any] | None, optional
        Positional arguments passed to the function.
    kwargs : Mapping[str, Any] | None, optional
        Keyword arguments passed to the function.
    name : str | None, optional
        Display name for the operation. Defaults to ``function``.
    dt : datetime | None, optional
        UTC timestamp of the call. Defaults to the current UTC time.
    """

    item_type: ClassVar[str] = "function_call"

    def __init__(
        self,
        module: str,
        function: str,
        args: Sequence[Any] | None = None,
        kwargs: Mapping[str, Any] | None = None,
        name: str | None = None,
        dt: datetime | None = None,
    ) -> None:
        super().__init__(name=name or function, dt=dt)
        self.module: str = module
        self.function: str = function
        self.args: list[Any] = [_compact_value(a) for a in (args or ())]
        self.kwargs: dict[str, Any] = (
            {str(k): _compact_value(v) for k, v in kwargs.items()} if kwargs else {}
        )

    def to_json(self) -> dict[str, Any]:
        """Serialize this function call provenance item to JSON.

        Returns
        -------
        dict[str, Any]
            JSON-compatible dictionary with ``module``, ``function``, ``args``, and ``kwargs``.
        """
        payload = self._base_json()
        payload["module"] = self.module
        payload["function"] = self.function
        payload["args"] = list(self.args)
        payload["kwargs"] = dict(self.kwargs)
        return payload

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> FunctionCallProvenanceItem:
        """Deserialize a ``FunctionCallProvenanceItem`` from JSON.

        Parameters
        ----------
        data : dict[str, Any]
            Serialized dictionary produced by :meth:`to_json`.

        Returns
        -------
        FunctionCallProvenanceItem
            Reconstructed ``FunctionCallProvenanceItem`` instance.
        """
        instance = cls(
            module=str(data["module"]),
            function=str(data["function"]),
            args=None,
            kwargs=None,
            name=str(data["name"]) if "name" in data else None,
            dt=_parse_iso_utc(str(data["datetime"])) if "datetime" in data else None,
        )
        instance.args = list(data.get("args") or [])
        instance.kwargs = dict(data.get("kwargs") or {})
        return instance

    def to_cf_string(self) -> str:
        """Format this function call as a CF-compliant history line.

        Returns
        -------
        str
            String formatted as ``"[ISO_DATETIME] name: module.function(args, kwargs)"``.
        """
        ts = _format_iso_utc(self.datetime)
        parts = [repr(a) for a in self.args]
        parts.extend(f"{k}={v!r}" for k, v in self.kwargs.items())
        call_sig = f"{self.module}.{self.function}({', '.join(parts)})"
        return f"[{ts}] {self.name}: {call_sig}"


@register_provenance_item
class MessageProvenanceItem(BaseProvenanceItem):
    """Provenance item capturing a human-readable operational milestone or message.

    Parameters
    ----------
    name : str
        Name of the milestone or operation.
    message : str
        Human-readable description of the event.
    dt : datetime | None, optional
        UTC timestamp of the event. Defaults to the current UTC time.
    """

    item_type: ClassVar[str] = "message"

    def __init__(self, name: str, message: str, dt: datetime | None = None) -> None:
        super().__init__(name=name, dt=dt)
        self.message: str = message

    def to_json(self) -> dict[str, Any]:
        """Serialize this message provenance item to JSON.

        Returns
        -------
        dict[str, Any]
            JSON-compatible dictionary with ``message``.
        """
        payload = self._base_json()
        payload["message"] = self.message
        return payload

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> MessageProvenanceItem:
        """Deserialize a ``MessageProvenanceItem`` from JSON.

        Parameters
        ----------
        data : dict[str, Any]
            Serialized dictionary produced by :meth:`to_json`.

        Returns
        -------
        MessageProvenanceItem
            Reconstructed ``MessageProvenanceItem`` instance.
        """
        return cls(
            name=str(data["name"]),
            message=str(data["message"]),
            dt=_parse_iso_utc(str(data["datetime"])) if "datetime" in data else None,
        )

    def to_cf_string(self) -> str:
        """Format this message item as a CF-compliant history line.

        Returns
        -------
        str
            String formatted as ``"[ISO_DATETIME] name: message"``.
        """
        ts = _format_iso_utc(self.datetime)
        return f"[{ts}] {self.name}: {self.message}"
