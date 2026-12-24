"""Record the column names a fit uses, and check that user columns never collide.

Used by ``tests/test_working_column_names.py``. :func:`record_names` runs a callable
while pandas is patched to note every string column label that is written to, read
from, or created in any DataFrame. Those names are the candidates a user column could
collide with: the test renames a user column to each candidate (or adds an extra column
under it) and checks that the results do not change.
"""

import contextlib
from typing import Any, Callable, Iterator, Set

import pandas as pd
from pandas.core.groupby.generic import DataFrameGroupBy


def _labels(key: Any) -> Set[str]:
    if isinstance(key, str):
        return {key}
    if isinstance(key, (list, tuple, pd.Index)):
        return {k for k in key if isinstance(k, str)}
    return set()


def _frame_labels(obj: Any) -> Set[str]:
    if isinstance(obj, pd.DataFrame):
        names = {c for c in obj.columns if isinstance(c, str)}
        names.update(n for n in obj.index.names if isinstance(n, str))
        return names
    if isinstance(obj, pd.Series) and isinstance(obj.name, str):
        return {obj.name}
    return set()


@contextlib.contextmanager
def _recording(seen: Set[str]) -> Iterator[None]:
    patches = []

    def patch(owner: Any, attr: str, make: Callable[[Callable], Callable]) -> None:
        original = getattr(owner, attr)
        patches.append((owner, attr, original))
        setattr(owner, attr, make(original))

    def on_key(original: Callable) -> Callable:
        def wrapper(self: Any, key: Any, *args: Any, **kwargs: Any) -> Any:
            seen.update(_labels(key))
            return original(self, key, *args, **kwargs)

        return wrapper

    def on_result(original: Callable) -> Callable:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            out = original(*args, **kwargs)
            seen.update(_frame_labels(out))
            return out

        return wrapper

    def on_assign(original: Callable) -> Callable:
        def wrapper(self: Any, **kwargs: Any) -> Any:
            seen.update(k for k in kwargs if isinstance(k, str))
            return original(self, **kwargs)

        return wrapper

    def on_insert(original: Callable) -> Callable:
        def wrapper(self: Any, loc: Any, column: Any, *args: Any, **kwargs: Any) -> Any:
            seen.update(_labels(column))
            return original(self, loc, column, *args, **kwargs)

        return wrapper

    def on_groupby(original: Callable) -> Callable:
        def wrapper(self: Any, by: Any = None, *args: Any, **kwargs: Any) -> Any:
            seen.update(_labels(by))
            return original(self, by, *args, **kwargs)

        return wrapper

    def on_contains(original: Callable) -> Callable:
        def wrapper(self: Any, key: Any) -> bool:
            if isinstance(key, str):
                seen.add(key)
            return original(self, key)

        return wrapper

    patch(pd.DataFrame, "__getitem__", on_key)
    patch(pd.DataFrame, "__setitem__", on_key)
    patch(pd.DataFrame, "assign", on_assign)
    patch(pd.DataFrame, "insert", on_insert)
    patch(pd.DataFrame, "groupby", on_groupby)
    for name in ("rename", "merge", "reset_index", "pivot", "pivot_table", "join"):
        patch(pd.DataFrame, name, on_result)
    patch(pd, "merge", on_result)
    patch(pd, "concat", on_result)
    for name in ("agg", "aggregate", "sum", "mean", "first", "size", "count"):
        patch(DataFrameGroupBy, name, on_result)
    patch(pd.Index, "__contains__", on_contains)
    try:
        yield
    finally:
        for owner, attr, original in reversed(patches):
            setattr(owner, attr, original)


def record_names(run: Callable[[], Any]) -> Set[str]:
    """String column labels used while ``run()`` executes.

    ``run`` is called twice and only the names seen both times are kept, so a column
    named at random (a uuid suffix) drops out.
    """
    first: Set[str] = set()
    with _recording(first):
        run()
    second: Set[str] = set()
    with _recording(second):
        run()
    return first & second
