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
whatever that object's class defines. And where the ledger shows its opening
notice (Python 3.9-3.11, see below), Python's default warning display reads the
source line the notice is attributed to, to print it with the notice: normally
your ``with`` statement, or the code that called ``__enter__`` when something
else opens the ledger, such as ``contextlib.ExitStack``. That read is done by
the ``warnings`` module.)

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
both the reconciliation and its ``results``. :func:`~diff_diff.event_study`
records one entry for the estimator it fits, which ``entry_for`` finds from the
returned table.

``LinearRegression.fit()`` is recorded too. It takes the rows themselves, not
column names, so every NumPy array, list, tuple, Series, pandas Index or pandas
extension array among its parameters and arguments
(``X``, ``y``, weights, cluster ids, a resolved survey design) is recorded as a
digest with its shape, never as values; a DataFrame also keeps its column names.
An object of any other type (your own subclass of one of these, or of a number,
included), or one that holds such objects, is marked as not recordable (see
below) and is not read.
These digests depend on row order, because ``fit`` matches rows by position, and
leave out any pandas index, which ``fit`` ignores. ``data`` holds one fingerprint
of ``X`` and ``y`` together and the number of rows; ``to_dataframe`` and
``summary`` use it, and show no dataset when ``X`` or ``y`` is not recordable.
Two specifications with different columns in ``X`` therefore count as two
datasets. Its ``result`` is the number of coefficients. ``fit`` returns the
object it was called on, so after a refit ``entry_for`` finds the latest entry.

The ledger reads settings and arguments before ``fit`` does. An object that gives
a different value each time it is read (a ``__float__`` that counts its calls,
for example) is therefore not supported while a ledger is open, for any
estimator: the fit can then see a different value.

Each entry holds:

- ``class_name``, ``source``, ``kind`` (``estimator``, ``diagnostic`` or
  ``other``), ``status`` (``ok`` or ``error``, with the error message);
- ``params``: the estimator's ``get_params()`` (for ``LinearRegression``, its
  constructor arguments). For your own subclass, the settings of the diff-diff
  class it extends are included even when its constructor does not take them.
  If ``get_params()`` fails (a constructor with ``**kwargs``, for example), only
  those settings are recorded, and it counts as a recorder error.
  An object passed as a
  parameter (a learner, for example) is recorded by its own parameters when
  it exposes them, through ``get_params()`` or constructor arguments stored
  under the same names, and a numpy random generator as a digest of its state;
  otherwise (for example a learner whose constructor takes ``**kwargs``) as
  ``["<not recordable>", class name]``, which marks that part of the record
  incomplete and counts as a recorder error (see below);
- ``arguments``: every ``fit()`` parameter, with defaults filled in (for
  ``event_study``, the arguments passed to it, with ``estimator`` as its name). A
  parameter whose default means "not passed" (for example
  ``TwoWayFixedEffects``' ``time`` when ``post`` is given) is left out. The
  elements of ``*args`` are recorded as a list. ``**kwargs`` entries are
  recorded by name; a name that repeats a parameter's, or starts with ``*``,
  is prefixed with ``**``. For a ``fit`` on your own subclass decorated with
  ``functools.wraps`` (it has ``__wrapped__``), only the arguments that were
  passed are recorded, since the
  defaults that run are not known; they are named by the signature the
  decorator reports (``functools.wraps``) where it agrees with the decorator's
  own parameters, and by those parameters otherwise. A DataFrame is recorded as a
  fingerprint plus its shape and column names, never its values; a Series
  (a weight vector, a selector) as a digest of its values and index in order
  (for ``LinearRegression``, of its values only). A results
  object fitted earlier in the same ledger is recorded as a reference to that
  entry; one from elsewhere as its class and a digest of its full state (its
  fields and attributes, tables and arrays included). A value it cannot record,
  such as a one-shot iterator (a generator passed as ``covariates``), is
  stored as ``["<not recordable>", type name]`` and counts as a recorder
  error, so two calls that differ only there never look complete and equal;
- ``result``: for scalar results, ``att``, ``se``, ``t_stat``, ``p_value`` and
  ``conf_int``; for event-study style results, only the number of
  coefficients; for ``event_study``, the record of the estimator's own results,
  not of the returned table; for diagnostics, their scalar fields under ``fields`` (for
  example the bounds and robust interval of ``HonestDiD``, ``power`` and
  ``mdv`` of ``PreTrendsPower``, ``twfe_estimate`` of
  ``BaconDecomposition``).

A fit that raises is recorded with ``status="error"``, and its exception is
re-raised unchanged. A call that Python rejects before ``fit`` runs (a missing
required argument, for example) is not a fit and leaves no entry. The entry keeps the exception's message, which can quote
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
- ``SieveLearner``, and work done outside diff-diff.
- A ``fit`` that your own subclass of ``LinearRegression`` defines. A
  ``LinearRegression.fit`` it inherits or calls is recorded.
- Fits started in a context copied while another fit was running (for
  example a ``copy_context()`` taken inside your own estimator subclass's
  ``fit``), while that fit is still running: the context inherits its "fit in
  progress" state, so such a fit counts as part of it for as long as it runs,
  even after the original fit returns. Fits started in the copied context
  once both have returned are recorded.
- A ``fit`` on your own subclass that is not a plain function: a classmethod
  or staticmethod, or one a decorator turns into another kind of object
  (``functools.lru_cache``, ``functools.partialmethod``, a callable
  instance). The ledger does not watch such a ``fit`` itself. A diff-diff
  ``fit`` it calls through the class when it runs (``super().fit(...)``) is
  recorded as usual; one it captured when the class was defined
  (``partialmethod(DifferenceInDifferences.fit, ...)``) is recorded on
  Python 3.12 and later but not where ``fit`` is wrapped.
- On Python 3.9-3.11 (and wherever the ledger falls back to wrapping, see
  below): a bound method saved before the block (``f = est.fit``).
- A fit started from code the ledger itself runs while recording a fit's
  arguments (an object's ``get_params()`` or ``repr()``): it is part of the
  fit being recorded.
- On Python 3.12 and later: a fit started from a debugger or trace function
  (for example evaluated at a ``pdb`` prompt). A fit whose end is hidden from
  the ledger, as when you quit ``pdb`` at the return of a ``fit`` that raised,
  leaves no entry, and counts as a recorder error if it was being recorded. A
  fit that encloses it is still recorded. The ledger finds such a fit later
  (when another fit starts or ends, a ledger opens or closes, or its thread
  exits) and only counts it then; its warning is issued when its ledger
  closes, and one found after that shows only in
  :meth:`~diff_diff.FitLedger.summary`.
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

Except for ``LinearRegression`` (above), the data fingerprint does not depend on row order, or on the order of columns
with different names, and identifies the same rows within a session (columns
that share a name are compared by their positions among themselves, and a
categorical column's categories and their order are part of it); it is not
meant to match across library versions. It is computed over the whole frame on
every recorded fit, unused columns included: about 2 ms at 10,000 rows and
165 ms at a million rows by six columns, so pass only the columns a
specification uses when fitting large frames in a loop.
``recorded_at`` comes from the local clock and shows order, not proof of time.

How fits are recorded, and warnings
-----------------------------------

**Python 3.12 and later.** The ledger watches the code of each estimator's
``fit`` through ``sys.monitoring`` (PEP 669), using tool id 3, or 4 if 3 is
taken, under the name ``diff_diff.FitLedger``. Nothing is wrapped and no class
is modified, so warnings raised inside ``fit`` are attributed exactly as they
are without a ledger, and no notice is shown. A ``fit`` saved before the block
or called under another name (``other = DifferenceInDifferences.fit``, or
another estimator class's ``fit`` assigned as a different method) is
recorded. While monitoring is on, every exception that passes through a
Python function costs a little more (about 0.1 microseconds per function it
leaves), in every thread. It is on until the last ledger closes and the last
fit it recorded, or counted as part of one, returns. For a fit whose end was
hidden from the ledger, that is when its thread exits, the next monitored fit
starts, or a ledger opens or closes, whichever comes first.

Some classes are wrapped instead, as on older Pythons (below): a ``fit`` on
your own subclass that is decorated (it has ``__wrapped__``, as
``functools.wraps`` sets, or the decorator returns a function defined inside
it), defined inside a function (a factory, or
a class defined in a function or test) rather than in a class at module level,
takes its receiver through ``*args`` (``def fit(*args, **kwargs)``), is a
function of another name assigned as ``fit`` (``fit = fit_impl``), or is a
generator or coroutine. A ledger can tell such a ``fit`` apart from other
functions only by wrapping it, and the rule for wrapped ``fit`` methods below
then applies to it. No notice is shown for such a class. A generator or
coroutine ``fit`` is recorded when it returns its generator or coroutine
object, not when that is consumed. If tool ids 3 and 4 are both in use by
other tools, every ``fit`` that is a plain function is wrapped and the notice
below is shown.

**Python 3.9-3.11.** While a ledger is open anywhere in the process, each
estimator's ``fit`` that is a plain function, and ``LinearRegression.fit``, is
wrapped, in every thread, whether or not that thread records.

**Wrapped fit methods.** A wrapped ``fit`` is called through extra frames in
``diff_diff/fit_ledger.py``, directly above it: two while the call is being
recorded, one otherwise. A warning's ``stacklevel`` counts frames up from
where it is raised, so a count that crosses them lands that many frames short
of where it lands without a ledger:

- a count that ends on one of them attributes the warning to
  ``diff_diff/fit_ledger.py`` instead of your code. Most often that is
  ``stacklevel=2`` in a wrapped ``fit`` itself, a library ``fit`` that your
  subclass's ``fit`` calls (``super().fit(...)``) included where library
  classes are wrapped too;
- a count that passes them names a frame below the one it names without a
  ledger: in a recorded call, ``stacklevel=4`` in ``fit`` names the line that
  called ``fit``, not that line's caller's caller.

A count that stays below every wrapper frame, such as the default
``stacklevel=1``, is unaffected. The body of a generator or coroutine ``fit``
runs after its own wrapper has returned, so it counts through whatever
resumed it, by the same rule. Two things follow for the warnings that land on
the ledger's frames:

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
or closing the last one may deadlock, because it scans every estimator class
and reads, or for a wrapped class assigns, its ``fit``, and a metaclass
``__setattr__`` that waits on another thread can block it. The same holds for
an audit hook (``sys.addaudithook``) that opens a ledger, waits on another
thread that does, or refuses ``sys.monitoring.register_callback``,
``sys._getframe`` or ``sys._current_frames``: the ledger can trigger those
events while it holds its locks. A frame read refused when a monitored fit
starts or ends can leave the fit unrecorded. When the read at its end is
refused, the ledger keeps the fit's frame, and monitoring can stay on after the
last ledger closes, until a later sweep can read frames: for example when a
ledger opens or closes, when a monitored fit starts or a monitored fit enclosing
it returns, or when the fit's thread exits.

.. autoclass:: diff_diff.FitLedger
   :members: entries, entry_for, to_dataframe, to_dict, to_json, from_json, verify, summary
   :no-index:
