# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, TypeVar, overload

from earthkit.utils.config import is_provenance_enabled
from earthkit.utils.provenance.dispatch import append_to_provenance, merge_provenance
from earthkit.utils.provenance.items import FunctionCallProvenanceItem, MessageProvenanceItem

F = TypeVar("F", bound=Callable[..., Any])


def _collect_sources(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any]:
    """Collect positional and keyword arguments as candidate provenance sources.

    Parameters
    ----------
    args : tuple[Any, ...]
        Positional arguments passed to the decorated function.
    kwargs : dict[str, Any]
        Keyword arguments passed to the decorated function.

    Returns
    -------
    list[Any]
        Combined list of argument objects.
    """
    return [*args, *kwargs.values()]


@overload
def with_provenance(func: F) -> F: ...


@overload
def with_provenance(func: None = None, *, name: str | None = None) -> Callable[[F], F]: ...


def with_provenance(
    func: F | None = None,
    *,
    name: str | None = None,
) -> F | Callable[[F], F]:
    """Decorate a function to automatically record its call in provenance.

    When ``track-provenance`` is ``False``, the wrapped function is invoked
    directly with negligible overhead. When enabled, a
    :class:`FunctionCallProvenanceItem` is created, merged with any provenance
    graphs found on the input arguments, and attached to the returned object.

    Parameters
    ----------
    func : F | None, optional
        Function to wrap when used as ``@with_provenance``.
    name : str | None, optional
        Optional display name override for the provenance item.

    Returns
    -------
    F | Callable[[F], F]
        Wrapped function or decorator factory.
    """

    def decorator(target_func: F) -> F:
        """Wrap ``target_func`` with provenance tracking.

        Parameters
        ----------
        target_func : F
            Target callable to decorate.

        Returns
        -------
        F
            Decorated callable.
        """

        @functools.wraps(target_func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = target_func(*args, **kwargs)
            if not is_provenance_enabled():
                return result

            item = FunctionCallProvenanceItem(
                module=target_func.__module__,
                function=target_func.__name__,
                args=args,
                kwargs=kwargs,
                name=name,
            )
            sources = _collect_sources(args, kwargs)
            if sources:
                return merge_provenance(result, sources, target_item=item)
            return append_to_provenance(result, item)

        return wrapper  # type: ignore[return-value]

    if func is not None:
        return decorator(func)
    return decorator


def with_provenance_message(
    message: str,
    *,
    name: str | None = None,
) -> Callable[[F], F]:
    """Decorate a function to record a human-readable ``MessageProvenanceItem``.

    When ``track-provenance`` is ``False``, the wrapped function executes
    without creating or attaching provenance metadata.

    Parameters
    ----------
    message : str
        Descriptive message recorded in the provenance node.
    name : str | None, optional
        Optional operation name override. Defaults to the function name.

    Returns
    -------
    Callable[[F], F]
        Decorator that attaches a ``MessageProvenanceItem`` to the result.
    """

    def decorator(target_func: F) -> F:
        """Wrap ``target_func`` with message provenance tracking.

        Parameters
        ----------
        target_func : F
            Target callable to decorate.

        Returns
        -------
        F
            Decorated callable.
        """

        @functools.wraps(target_func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = target_func(*args, **kwargs)
            if not is_provenance_enabled():
                return result

            item = MessageProvenanceItem(
                name=name or target_func.__name__,
                message=message,
            )
            sources = _collect_sources(args, kwargs)
            if sources:
                return merge_provenance(result, sources, target_item=item)
            return append_to_provenance(result, item)

        return wrapper  # type: ignore[return-value]

    return decorator
