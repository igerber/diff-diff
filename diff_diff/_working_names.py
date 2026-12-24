"""Names for the working columns a fit adds to its copy of the data.

A fit that adds a column under a fixed name (``_never_treated``, ``_y_tilde``, ...)
would overwrite a user column of the same name, or read the user's column in place of
its own. Each fit therefore takes its working names from :func:`_unused_name` or
:func:`_unused_names`: the readable name when the data does not use it, otherwise the
same name with ``_`` appended until it is free.

A working column's free name can be a name the user passed for a column the data does
not hold (``_treatment_post_`` when the data has ``_treatment_post``). A fit therefore
checks every column the user declares against the caller's data before it adds a working
column (:func:`_require_columns`, or the estimator's own missing-column check), so a
generated working column never satisfies a reference to a user column.

This module imports no other diff_diff module, so every module can import it.
"""

from typing import Any, Iterable, List, Mapping, Set

__all__ = ["_require_columns", "_unused_name", "_unused_names", "_unused_suffix"]


def _taken(data: Any) -> Set[Any]:
    """Column labels and index level names of ``data``, or ``data`` as a set of names."""
    columns = getattr(data, "columns", None)
    if columns is None:
        return set(data)
    taken = set(columns)
    index = getattr(data, "index", None)
    if index is not None:
        taken.update(name for name in index.names if name is not None)
    return taken


def _require_columns(data: Any, columns: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` when ``data`` lacks a column the user declared.

    Call it on the caller's data, before any working column is added (see the module
    docstring).

    Parameters
    ----------
    data : pandas.DataFrame
        The caller's data.
    columns : mapping
        Role label (``"Outcome"``, ``"Cluster"``) -> a column name, a list or tuple of
        names, or None (nothing declared). A tuple that is itself a column label of
        ``data`` counts as that one label.

    Raises
    ------
    ValueError
        ``"<role> column '<name>' not found in data"`` for the first absent column.
    """
    present = data.columns
    for role, value in columns.items():
        if value is None:
            continue
        if not isinstance(value, list):
            try:
                if value in present:  # one label, a tuple label included
                    continue
            except TypeError:
                pass
        names = value if isinstance(value, (list, tuple)) else [value]
        for name in names:
            if name is not None and name not in present:
                raise ValueError(f"{role} column '{name}' not found in data")


def _unused_name(name: str, data: Any, reserved: Iterable[Any] = ()) -> str:
    """``name`` for a working column, changed if needed: never a name ``data`` uses.

    Parameters
    ----------
    name : str
        The readable name the fit would use.
    data : pandas.DataFrame or iterable of names
        The frame the column goes into (its columns and index level names are taken),
        or the names already in use.
    reserved : iterable of names, optional
        Further names to avoid: names the user declared for columns that ``data`` may
        not hold.

    Returns
    -------
    str
        ``name`` itself when it is free, otherwise ``name`` followed by as many ``_``
        as it takes to be free.
    """
    taken = _taken(data) | set(reserved)
    while name in taken:
        name += "_"
    return name


def _unused_names(bases: Iterable[str], data: Any) -> List[str]:
    """One free name per entry of ``bases``, in order, never two the same.

    Each name is picked as :func:`_unused_name` does, against the names ``data`` uses
    plus the names already picked here, so two bases never get one name even before
    their columns are written.
    """
    taken = _taken(data)
    names = []
    for base in bases:
        name = base
        while name in taken:
            name += "_"
        taken.add(name)
        names.append(name)
    return names


def _unused_suffix(suffix: str, variables: Iterable[str], data: Any) -> str:
    """Return ``suffix`` with ``_`` appended until no ``f"{v}{suffix}"`` is taken.

    For helpers that write one derived column per variable (for example the
    within transformation's ``f"{var}_demeaned"``): with the returned suffix no
    derived column overwrites a column of ``data`` (or an index level).
    Distinct variables keep distinct derived names, since they share the suffix.
    """
    taken = _taken(data)
    names = list(variables)
    while any(f"{v}{suffix}" in taken for v in names):
        suffix += "_"
    return suffix
