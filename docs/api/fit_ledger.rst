FitLedger
=========

``FitLedger`` keeps a record of the estimator and diagnostic fits made inside
a ``with`` block: which class was fitted, with which parameters, on which data,
with which other arguments, and what it returned. Use it to see every
specification an analysis tried, not only the one that was reported. That
matters most when an AI agent runs the analysis, because the record of what
was run is more reliable than the agent's account of it.

It is off unless you open one. Nothing is written to disk and nothing leaves
the process: :meth:`~diff_diff.FitLedger.to_json` returns a string, and you
decide where it goes. (This is a statement about diff-diff's own code: to
record an unusual argument the ledger may call its ``repr()``, which runs
whatever that object's class defines. And Python's default warning display
reads the source line the opening notice described below is attributed to, to
print it with the notice: normally your ``with`` statement, or the code that
called ``__enter__`` when something else opens the ledger, such as
``contextlib.ExitStack``. That read is done by the ``warnings`` module.)

.. code-block:: python

   from diff_diff import (
       CallawaySantAnna,
       FitLedger,
       SunAbraham,
       generate_staggered_data,
   )

   df = generate_staggered_data(n_units=60, n_periods=8, seed=3)
   columns = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")

   with FitLedger() as ledger:
       cs = CallawaySantAnna().fit(df, **columns)
       cs_ny = CallawaySantAnna(control_group="not_yet_treated").fit(df, **columns)
       sa = SunAbraham().fit(df, **columns)

   print(ledger.summary())
   table = ledger.to_dataframe()        # one row per fit
   entry = ledger.entry_for(cs_ny)      # the entry that produced cs_ny

   text = ledger.to_json()              # a string; nothing is written
   assert FitLedger.from_json(text).verify() is None

What is recorded
----------------

One entry per ``fit()`` call that your code makes inside the block, on any
diff-diff estimator or diagnostic class (``HonestDiD``, ``PreTrendsPower`` and
``BaconDecomposition`` included). ``compute_honest_did``,
``compute_pretrends_power`` and ``compute_mdv`` record one entry each, tagged
with the function's name in ``source``. :meth:`~diff_diff.DesignLock.fit`
records one entry for the locked estimator, which ``entry_for`` finds from
both the reconciliation and its ``results``.

Each entry holds:

- ``class_name``, ``source``, ``kind`` (``estimator``, ``diagnostic`` or
  ``other``), ``status`` (``ok`` or ``error``, with the error message);
- ``params``: the estimator's ``get_params()``. An object passed as a
  parameter (a learner, for example) is recorded by its own parameters when
  it exposes them, through ``get_params()`` or constructor arguments stored
  under the same names, and a numpy random generator as a digest of its state;
  otherwise (for example a learner whose constructor takes ``**kwargs``) as
  ``["<not recordable>", class name]``, which marks that part of the record
  incomplete and counts as a recorder error (see below);
- ``arguments``: the ``fit()`` arguments. A DataFrame is recorded as a
  fingerprint plus its shape and column names, never its values; a Series
  (a weight vector, a selector) as a digest of its values and index in order. A results
  object fitted earlier in the same ledger is recorded as a reference to that
  entry; one from elsewhere as its class and a digest of its full state (its
  fields and attributes, tables and arrays included). A value it cannot record,
  such as a one-shot iterator (a generator passed as ``covariates``), is
  stored as ``["<not recordable>", type name]`` and counts as a recorder
  error, so two calls that differ only there never look complete and equal;
- ``result``: for scalar results, ``att``, ``se``, ``t_stat``, ``p_value`` and
  ``conf_int``; for event-study style results, only the number of
  coefficients; for diagnostics, their scalar fields under ``fields`` (for
  example the bounds and robust interval of ``HonestDiD``, ``power`` and
  ``mdv`` of ``PreTrendsPower``, ``twfe_estimate`` of
  ``BaconDecomposition``).

A fit that raises is recorded with ``status="error"``, and its exception is
re-raised unchanged. The entry keeps the exception's message, which can quote
values from the data (a unit identifier, for example): read an export before
sharing it. If the ledger itself fails to record part of a call, the
fit is unaffected: the entry carries ``recorder_error`` and one warning is
issued. If it cannot record the call at all, there is no entry, and the
"recorder errors" count in :meth:`~diff_diff.FitLedger.summary` (kept in the
export header) shows it.

Non-finite numbers are stored in the JSON-safe form ``{"$float": "nan"}``
(and ``"inf"``, ``"-inf"``); ``to_dataframe`` turns them back into floats.

What is not recorded
--------------------

- Fits the library makes on its own: bootstrap and jackknife refits, the
  replicates of ``diagnose_design`` and ``simulate_power``, the grids of
  ``HonestDiD.sensitivity_analysis`` and ``HonestDiD.power_by_M``,
  ``PreTrendsPower.power_at`` and ``sensitivity_to_honest_did``,
  ``EfficientDiD.hausman_pretest``, the placebo helpers
  (``run_placebo_test``, ``run_all_placebo_tests``, ``placebo_timing_test``,
  ``placebo_group_test``, ``permutation_test``, ``leave_one_out_test``),
  ``TwoWayFixedEffects.decompose``, ``sensitivity_plot``, and the checks that
  ``DiagnosticReport`` and ``BusinessReport`` run.
- ``LinearRegression`` and ``SieveLearner``, and work done outside diff-diff.
- Fits run in a context copied while another fit was running (for example a
  ``copy_context()`` taken inside your own estimator subclass's ``fit``):
  that context inherits the "fit in progress" state, so its fits count as
  part of the outer one.
- A bound method saved before the block (``f = est.fit``), and a ``fit``
  defined as a classmethod or staticmethod on your own subclass.
- Fits in a thread or context that does not inherit the ledger. The ledger
  lives in a ``contextvars.ContextVar``: ``contextvars.copy_context()``,
  asyncio tasks and ``asyncio.to_thread`` inherit it; plain
  ``threading.Thread`` workers do not on Python builds where threads start
  with an empty context. A fit that finishes after the block exits is not
  recorded.

How far the record can be trusted
---------------------------------

Entries are hash-chained, and the header stores the entry count and a digest
of the last entry. :meth:`~diff_diff.FitLedger.verify` reports an edited,
deleted, reordered or truncated entry, or an edited header. The chain has no
secret key: someone who rewrites the whole export can make it verify again. The
ledger is a record for honest review, not a defence against a determined
editor, and it only sees fits that go through diff-diff.

The data fingerprint does not depend on row order, or on the order of columns
with different names, and identifies the same rows within a session (columns
that share a name are compared by their positions among themselves, and a
categorical column's categories and their order are part of it); it is not
meant to match across library versions. It is computed over the whole frame on
every recorded fit, unused columns included: about 2 ms at 10,000 rows and
165 ms at a million rows by six columns, so pass only the columns a
specification uses when fitting large frames in a loop.
``recorded_at`` comes from the local clock and shows order, not proof of time.

Warnings while a ledger is open
-------------------------------

While a ledger is open anywhere in the process, each estimator's ``fit`` is
wrapped, in every thread, whether or not that thread records. A warning raised
inside ``fit`` is then attributed to the wrapper in ``diff_diff/fit_ledger.py``
instead of the line that called ``fit``. Two things follow:

- A warning filter limited to a module (``warnings.filterwarnings(...,
  module="mypackage")``, or ``-W`` with a module field) no longer matches those
  warnings, so, for example, a module-scoped "error" filter does not turn them
  into exceptions. Filters on category or message are unaffected.
- The "show once per location" rule treats every call site as one location, so
  a repeated warning from two different lines of your code is shown once.

Opening a ledger when no other ledger is open issues one ``UserWarning`` that
says so (the message starts with "FitLedger is open"; filter it by that message
to silence it). It is issued again the next time that happens, even from the
same line, and again after a delivery that raised.
Nothing is wrapped until that warning has been shown. While it is being shown,
opening another ledger (from any thread, or from a handler of that warning)
raises ``RuntimeError``; open it again once the first ledger is open. When
the last ledger closes, the original methods are restored and attribution is
back to normal, except for a ``fit`` method saved inside the block
(``f = est.fit``): it keeps the wrapper, and calling it after the last ledger
closes issues a ``UserWarning`` saying so (look the method up again to call the
original). That warning never stops the fit, even when warnings are errors.
After the first ledger has closed, defining an estimator subclass runs one
check that removes a recording wrapper copied into the new class (as
``@dataclass(slots=True)`` does when it rebuilds a class). If your code relies on module-scoped warning filters, open the
ledger around a script, not around a long-running service.

Estimator subclasses with a custom metaclass are not supported with a ledger
(input contract IC-17): in a process that defines one, opening the first ledger
or closing the last one may deadlock, because it assigns ``fit`` on every
estimator class and a metaclass ``__setattr__`` that waits on another thread
can block it.

.. autoclass:: diff_diff.FitLedger
   :members: entries, entry_for, to_dataframe, to_dict, to_json, from_json, verify, summary
   :no-index:
