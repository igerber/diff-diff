FitLedger
=========

``FitLedger`` keeps a record of the estimator and diagnostic fits made inside
a ``with`` block: which class was fitted, with which parameters, on which data,
with which other arguments, and what it returned. Use it to see every
specification an analysis tried, not only the one that was reported. That
matters most when an AI agent runs the analysis, because the record of what
was run is more reliable than the agent's account of it.

A ledger can also cover a whole project: turn recording on once, and every
Python process in the project records its fits (see `Project ledger`_).

Both are off unless you turn them on, and nothing is ever sent anywhere. A
ledger opened with ``with`` writes nothing to disk:
:meth:`~diff_diff.FitLedger.to_json` returns a string, and you decide where it
goes. A project ledger writes files in the project folder, and only there.
(This is a statement about diff-diff's own code: to
record an unusual argument the ledger may call its ``repr()``, which runs
whatever that object's class defines. And where the ledger shows its opening
notice (Python 3.11, see below), Python's default warning display reads the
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
   table = ledger.to_dataframe()        # one row per entry
   entry = ledger.entry_for(cs_ny)      # the entry that produced cs_ny

   text = ledger.to_json()              # a string; nothing is written
   assert FitLedger.from_json(text).verify() is None

A section for the write-up
--------------------------

:meth:`~diff_diff.FitLedger.report` returns a Markdown section that lists every
entry: the settings in which the fits differ, the data and the result of each,
robustness checks, failed calls, and what the list can miss. Paste it into the
report, so that a reader sees every specification that was tried.

.. code-block:: python

   from diff_diff import CallawaySantAnna, FitLedger, generate_staggered_data

   df = generate_staggered_data(n_units=60, n_periods=8, seed=3)
   columns = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")

   with FitLedger() as ledger:
       cs = CallawaySantAnna().fit(df, **columns)
       cs_ny = CallawaySantAnna(control_group="not_yet_treated").fit(df, **columns)

   print(ledger.report(cs))             # marks cs as the fit behind the headline
   section = ledger.report([cs, cs_ny], "The mean of the two estimates.")

- ``presented`` marks the fits behind the headline. Pass a result, an entry of
  ``entries``, a row number (the position in ``entries``, from 0), or a list of
  these. A result of ``aggregate()`` stands for the fit it came from, if
  ``aggregate()`` ran while fits were recorded. A result object is known only to
  the process that recorded it: for a ledger loaded from JSON, and for a project
  read in another process, pass the row number.
  ``LinearRegression.fit()`` returns the regression itself, which stands for its
  latest fit: when that one was not recorded here, it is refused.
- ``derivation`` says in a sentence how the headline was computed from them. It
  is printed as the author's statement, which the ledger does not check.
- For a project, ``label`` and ``script`` select fits (``*`` and ``?`` are
  wildcards). ``since`` selects fits from a time on, in any ledger. ISO text
  without an offset is read as UTC, like ``recorded_at``; a ``datetime`` needs a
  time zone. The section says how many entries are left out, unless the
  ledger is empty.

Fits that are equal in class, settings, data and recorded result share one row,
with all their row numbers. A fit without one overall estimate (an event study
only, or a ``LinearRegression``) shows its number of coefficients: what is
recorded of them is in the ``coefficients`` column of ``to_dataframe()``. Records
made by diff-diff 4.3.0 or earlier can hold a ``LinearRegression`` standard error that
is only rounding residue: take it from ``get_se()`` of the fit instead. Settings that are the same in every fit of an
estimator are listed once below the table. A robustness check stands in a table
of its own, with the row it was run on, and is not counted as a specification.
Of a failed call and of a recorder error only the type is shown, since the message can
quote data. An entry that cannot be read, because the record was edited, is
listed as such, and the section starts by saying that entries can be missing when
the records do not verify or a file is incomplete. For a project, its last part
names every line of a record file that no longer matches its digest. An edit that
also recomputes the digests is not detected. ``report()`` writes no file.

Against a design lock
~~~~~~~~~~~~~~~~~~~~~

With a :class:`~diff_diff.DesignLock` (see :doc:`design`), the section also says
which recorded fit is the locked analysis and how the others relate to it:

.. code-block:: python

   import numpy as np
   import pandas as pd

   from diff_diff import CallawaySantAnna, FitLedger, diagnose_design

   # 60 units over 8 periods; units 0 to 29 are treated from period 6 on.
   rng = np.random.default_rng(1)
   panel = pd.DataFrame(
       {"unit": np.repeat(range(60), 8), "period": np.tile(range(1, 9), 60)}
   )
   panel["first_treat"] = np.where(panel["unit"] < 30, 6, 0)
   treated = (panel["unit"] < 30) & (panel["period"] >= 6)
   panel["outcome"] = rng.normal(size=len(panel)) + 1.0 * treated

   planned = dict(outcome="outcome", unit="unit", time="period")
   with FitLedger() as ledger:
       diagnosis = diagnose_design(
           panel, **planned, first_treat="first_treat", estimators=[CallawaySantAnna()],
           cohort_periods=[3], n_treated=30, n_simulations=20, seed=1, progress=False,
       )
       lock = diagnosis.lock(estimand="The average effect on the treated units.")
       check = lock.fit(panel, first_treat="first_treat")
       other = CallawaySantAnna(control_group="not_yet_treated").fit(
           panel, **planned, first_treat="first_treat"
       )

   print(check.status)                              # "match"
   print(ledger.report(check, lock=lock))
   print(ledger.report(other, lock=lock))           # differs in control_group

The part "Locked design" gives, each with its row numbers:

- the row where the lock was made, and the calls of ``diagnose_design`` before it;
- the locked analysis, which is the fit that ``lock.fit()`` made: whether it has the
  locked estimator, settings and columns, and where its data and realized design
  differ from the diagnosed panel, with the numbers ("adoption cohorts (3, diagnosed
  2)"). An entry recorded by an older version shows its status ``match`` or
  ``deviates`` only;
- fits with the locked settings that were made outside the lock;
- how many other fits were recorded before the lock and after it;
- for each ``presented`` row, whether it is the locked analysis, and if not, the
  settings in which it differs.

Its limits:

- An entry is recorded when its call ends, by the local clock of its process. The
  order does not prove when the design was fixed. If the records hold
  no entry for the making of the lock, the section says so and gives one count.
- Settings are compared: the parameters and the other ``fit()`` arguments. The data
  and the realized design are not; :meth:`~diff_diff.DesignLock.reconcile` does that.
  The columns that name the treatment are not in the lock and are not compared.
- The estimator is compared by class name, so a subclass of the same name cannot be
  told apart. A fit made through another function, such as ``event_study``, is named
  as such and its settings are not compared.
- A setting recorded as a digest, and the outcome of a ``formula=`` fit, can stand under
  "What cannot be compared".
- The counts cover all entries that can be read, whatever the filters.

Project ledger
--------------

A ``with`` block covers one process. An analysis often takes several scripts,
sessions or AI agents. For that, turn recording on once for the project:

.. code-block:: python

   from diff_diff import FitLedger

   FitLedger.project_on()               # once, in the project folder

From then on, every Python process that works in the project and imports
diff-diff records its fits, without any change to the scripts. One call reads
all of them:

.. code-block:: python

   ledger = FitLedger.from_project()    # every fit, from every process
   print(ledger.summary())
   table = ledger.to_dataframe()        # with process, run, script, label and session
   ledger.verify()                      # None when the files are intact

   FitLedger.project_off()              # stops recording, keeps the records

Each process that records says so once, by its first recorded fit at the
latest, in one line on stderr that names the project folder and the off switch.

**From a terminal.** The same, without Python code:

.. code-block:: bash

   python -m diff_diff ledger on        # turn recording on (--shared / --no-shared)
   python -m diff_diff ledger status    # which project, how it was found, on or off
   python -m diff_diff ledger show      # the summary and one line per entry
   python -m diff_diff ledger report    # the Markdown section described above
   python -m diff_diff ledger off       # turn it off; the records are kept

``report`` takes ``--label``, ``--script``, ``--since``, ``--presented ROW``,
``--derivation TEXT`` and ``--lock FILE`` (a file written from ``lock.to_json()``); ``--label``, ``--script`` and ``--presented`` can be
repeated. ``ledger show`` prints the row numbers. A fit that another process
records in between can move later rows, so look the number up again then.

Each command takes the project folder as an optional last argument; without it,
the project is found as for ``project_on()`` (see "Which project" below), except
that the command does not look above its own file. ``on`` saves the setting in
``.diff-diff/config.json``, and writes the ignore rules in ``.diff-diff/.gitignore``
for a new ledger, with ``--shared`` or ``--no-shared``, or when that file is
missing; ``off`` changes only ``config.json``. Unlike ``project_on()``, the
command does not record itself and does not set ``DIFF_DIFF_LEDGER``. ``on`` and ``status`` add a line on stderr when
``DIFF_DIFF_LEDGER`` in the shell sends processes started from it elsewhere, or
turns recording off for them. Results go to stdout, problems to stderr. The exit
code is 0 when the command did its work; 1 when there is no project ledger, its
folder cannot be used, or ``show`` or ``report`` finds that the records do not
verify (the problem is printed on stderr, and what can be read on stdout); 2 for
wrong arguments, such as a row that does not exist or that the filters leave out, or a
file that holds no design lock. When the reader of stdout
goes away (``ledger show | head``), the command still does its work and keeps
its exit code.

**On and off.** Recording is on only while ``.diff-diff/config.json`` in the
project folder says so. Turning it off also reaches processes that are already
running, before their next fit; turning it on again resumes them. A process
that started while it was off records after ``project_on()`` in that process,
or after a restart. Two environment variables adjust a single process and its
children:

- ``DIFF_DIFF_LEDGER=off`` (or ``0``, ``false``, ``no``) records nothing.
- ``DIFF_DIFF_LEDGER=<project folder>`` records to that project from anywhere,
  for example for a script in another folder. Give the full path. Recording must
  already be on there; the variable never turns it on. It is read when
  diff-diff is imported. A worker started by forking (the ``fork`` start
  method of ``multiprocessing``) chooses its project again, as a process started
  at that moment would, and gives its notice with its first fit. A relative path
  in the variable still counts from the folder where diff-diff was imported.
  Workers of the ``forkserver`` start method (the default on Linux in Python
  3.14 and later) come from a server process that keeps the environment it
  started with: set the variable, or call ``project_on(path)``, before the
  first pool or process of that kind starts. If the parent switches projects
  or turns recording off later, start its workers with
  ``multiprocessing.get_context("spawn")``, whose workers start from the
  parent's environment at that moment.
- ``DIFF_DIFF_LEDGER_LABEL=<text>`` names the agent or session in the records.
  Set a different label for each agent you start: agents of one Claude Code
  session can share the session ID that is recorded next to it.

**Which project.** Without a ``path``, the project is the one
``DIFF_DIFF_LEDGER`` names, else the nearest one at or above the working
directory, else at or above the folder of the running script. All
worktrees of a git repository use the project of the main checkout. If there is
no project yet, ``project_on()`` creates one at the root of the main checkout,
or in the working directory outside git. A project folder owned by another user
is ignored unless the variable or ``path`` names it.

A child process chooses its project in the same way when it starts.
``project_on(path)`` also sets ``DIFF_DIFF_LEDGER`` to the project's full path
in the current process, so that its child processes record there wherever they
run (``project_on()`` without a ``path`` may set it too); ``project_off()``
restores it. To be sure that child processes record to the project, call
``project_on(path)`` or set ``DIFF_DIFF_LEDGER`` to its full path. With
``DIFF_DIFF_LEDGER=off``, the setting is saved, and neither the process nor its
children record.

**Private or shared.** The folder is ignored by git, so a colleague's clone does
not record. ``project_on(shared=True)`` lets you commit the setting, so that
recording is on in every clone; the records are never committed. Everyone who
runs the code in such a clone is then recorded, on their own machine only: the
line on stderr tells them, and ``DIFF_DIFF_LEDGER=off`` (in a shell profile, for
all projects) turns it off for them.
``shared=False`` makes it private again. If the setting was committed before,
also run ``git rm --cached .diff-diff/config.json .diff-diff/.gitignore``.
diff-diff keeps its rules in a marked block at the end of
``.diff-diff/.gitignore``; lines of your own above it stay as you wrote them.

**What the files hold.** One file per process in ``.diff-diff/records``, readable
only by you (on Windows, with the folder's permissions). Each has the entries
described below plus the process's start time, Python and diff-diff versions,
script name (relative to the project), label and Claude Code session ID if there
is one. Data columns, arrays and category names are saved as digests only. The
estimates are saved as values, with their event-time labels: for a calendar-time
event study these are the values of your time column as they are (dates, periods
or strings). Apart from such labels and the settings below, the
files never hold data rows, the command line, absolute paths, your user name, or
the message of a failed fit (its type only).
**Settings are saved as you give them**: column names, and a setting that names a
unit (``treated_unit="patient-1"``), are in the files.

**What it cannot show.**

- Anyone with your permissions can turn it off or delete the files. ``verify()``
  names a file that is missing or was shortened only if a later file has seen
  it; a process notes the 20 newest other files when it writes its first entry.
- Only fits made through diff-diff in a process that finds the project are seen.
  A process run with ``DIFF_DIFF_LEDGER=off`` leaves no trace. To include work
  from another machine, copy its files into ``.diff-diff/records`` under their own names. If you copy
  only some of them, or delete old ones yourself, ``verify()`` names the missing
  ones.
- A process that is still running or was killed is listed as "not closed". A fit
  that was killed midway leaves no entry.
- If an entry cannot be written (a full disk, for example), the fit goes on, one
  line on stderr says so, and the number of lost entries is saved with the next
  successful write. If there is none, the files do not show the loss.
- A process records up to 10,000 entries and only counts the rest
  (``max_entries_per_process`` in ``config.json``). The exact count is saved when
  the process ends or moves to another project; until then the summary says
  "at least".
- Test suites run inside the project are recorded too. Set
  ``DIFF_DIFF_LEDGER=off`` for them.

**Threads and copied contexts.** A project ledger covers every thread. A fit that
your code starts in another thread while a fit is running is its own entry.
Call ``project_on()`` and ``project_off()`` from one thread, before other threads
fit or start processes: fits and processes started while such a call runs may
record to the project before or after it.

A ``with`` block works as usual in a project that records: its fits are in both
ledgers. An incomplete part of a record raises no warning for the project ledger;
:meth:`~diff_diff.FitLedger.summary` counts it. In the files, a reference to an
earlier result also names its run: ``{"$from_entry": 3, "run": "1f0c..."}``.

What is recorded
----------------

One entry per ``fit()`` call that your code makes inside the block (or, in a
project that records, anywhere), on any
diff-diff estimator or diagnostic class (``HonestDiD``, ``PreTrendsPower`` and
``BaconDecomposition`` included). ``compute_honest_did``,
``compute_pretrends_power`` and ``compute_mdv`` record one entry each, tagged
with the function's name in ``source``. :meth:`~diff_diff.DesignLock.fit`
records one entry for the locked estimator, which ``entry_for`` finds from
both the reconciliation and its ``results``; its ``lock`` key holds the digest of
the lock and the status (None when the call failed), the status of its two parts
(``choices`` and ``design``), the items that differ and those not checked. The counts
of units, cohorts and periods stand there as numbers; the names of units do not. :func:`~diff_diff.event_study`
records one entry for the estimator it fits, which ``entry_for`` finds from the
returned table.

A robustness check that your code runs through one of these helpers is one entry,
whatever number of fits it makes inside:

- ``HonestDiD.sensitivity_analysis``, ``breakdown_value`` and ``power_by_M``, and
  ``sensitivity_plot``;
- ``PreTrendsPower.power_at`` and ``sensitivity_to_honest_did``;
- ``run_placebo_test``, ``run_all_placebo_tests``, ``placebo_timing_test``,
  ``placebo_group_test``, ``permutation_test`` and ``leave_one_out_test``;
- ``TwoWayFixedEffects.decompose`` and ``EfficientDiD.hausman_pretest``.

``source`` names the helper (``"HonestDiD.sensitivity_analysis"``,
``"run_placebo_test"``), ``class_name`` is the class it was called on, or for a
function the estimator it runs (``DifferenceInDifferences`` for the placebo
helpers, ``HonestDiD`` for ``sensitivity_plot``), and ``kind`` is
``diagnostic``. ``arguments`` are the helper's own, with defaults filled in; the
``ax`` passed to ``sensitivity_plot`` is left out. ``params`` is empty for the
functions, for ``hausman_pretest`` (called on the class) and for ``decompose``
(which does not use the estimator's settings). ``entry_for`` finds the entry from
the results object or table the helper returned, and for
``run_all_placebo_tests`` from each result in the returned dict; a helper that
returns a number, or ``sensitivity_plot``, gives nothing to look up. A helper that library code calls
(``DiagnosticReport``, for example) is not recorded.

The two design steps are one entry each, with ``kind`` ``diagnostic``:
:func:`~diff_diff.diagnose_design` (``class_name`` ``DesignDiagnosis``) and
:meth:`~diff_diff.DesignDiagnosisResults.lock` (``DesignLock``). The first holds the
size of the panel, the diagnosis's own fingerprint of the rows it used, and per
estimator the size and the minimum detectable effect; the second the digest of the
lock, its label and its estimand. The recorder does not read ``data`` in either
call, since rows after the first adoption are never read there, and leaves out
``progress``; a table given as the value of another argument is recorded by its type, while an
array inside ``estimator_kwargs`` is recorded as a digest. Unit
labels in ``treated_units`` are recorded as values when the list or mapping is
short, and as a digest when it is long or an array. ``report()`` lists these calls
under "Design steps", and they cannot be ``presented``.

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
datasets. Its ``result`` is the number of coefficients and, under
``coefficients``, the estimate, standard error, p-value and confidence interval
of the first 200, keyed by position (the intercept first when there is one),
using the fit's ``alpha`` and the same degrees-of-freedom rules as
:meth:`~diff_diff.linalg.LinearRegression.get_inference` without issuing extra
warnings. ``fit``
returns the object it was called on, so after a refit ``entry_for`` finds the
latest entry.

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
  entry (``{"$from_entry": 3}``); one from elsewhere as its class and a digest
  of its full state (its fields and attributes, tables and arrays included).
  A result computed by ``aggregate()`` from one fitted in the same ledger (for
  example ``CallawaySantAnnaResults.aggregate("event_study")``) also has
  ``derived_from``: that entry, and under ``via`` the ``aggregate`` step with
  its ``type``, ``weights`` and ``balance_e``. The entry is named even when the
  result ``aggregate`` was called on is gone by then
  (``fit(...).aggregate(...)``). The source must already have been recorded in
  the ledger open in that context when ``aggregate`` ran: a fit recorded later,
  even one that returns it, is not named. An ``aggregate`` called while nothing records (no ledger open in that
  context, the project's recording off) is not traced: its result has only the
  digest. ``WooldridgeDiDResults.aggregate`` changes the result itself instead
  of returning a new one: such a result is named by the latest entry that
  recorded it (its fit, or a fit that returned it) while its content is as that
  entry recorded it, and has only the digest once anything changed it. A
  result that another thread changes while a fit that takes or returns it is
  being recorded is out of contract (see the input contract, IC-18).
  A value it cannot record,
  such as a one-shot iterator (a generator passed as ``covariates``), is
  stored as ``["<not recordable>", type name]`` and counts as a recorder
  error, so two calls that differ only there never look complete and equal. The
  same holds for ``data`` that is not a table or an array (a list or a dict, for
  example), which may hold the rows themselves, and for such an element of
  ``*args``. Arrays are stored as digests with their shape wherever they
  appear, and a list, tuple, set or dict with more than 200 values as its length
  and a digest;
- ``result``: for scalar results, ``att``, ``se``, ``t_stat``, ``p_value`` and
  ``conf_int``; for event-study style results, the number of coefficients
  (``n``) and ``coefficients``: lists ``key`` (the event time), ``estimate``,
  ``se``, ``p_value``, ``conf_int_lower`` and ``conf_int_upper``, one value per
  coefficient, every row kept (for a result of another class whose ``att`` is an
  array: ``key`` by position, ``estimate``, and ``se`` when it has one value per
  estimate); for ``event_study``, the record of the
  estimator's own results plus the ``coefficients`` of the returned table. A
  direct ``CallawaySantAnna``, ``SunAbraham`` or ``ImputationDiD`` fit keeps its
  scalar headline; the coefficients of an ``aggregate("event_study")`` table are
  not recorded. For diagnostics, their scalar fields under ``fields`` (for
  example the bounds and robust interval of ``HonestDiD``, ``power`` and
  ``mdv`` of ``PreTrendsPower``, ``twfe_estimate`` of
  ``BaconDecomposition``). For a robustness helper, what it returned: the scalar
  fields of its results under ``fields`` (a single number, as from
  ``breakdown_value`` and ``power_at``, as ``value``; for ``hausman_pretest``
  also ``cohorts_compared``, the cohorts the test covers, while ``att_all`` and
  ``att_post`` cover every cohort their fit estimates), and for
  ``sensitivity_analysis``, ``sensitivity_plot``, ``power_by_M``,
  ``hausman_pretest`` and ``run_all_placebo_tests`` a ``grid``: ``n``, the number of rows, and
  ``columns``, one list each, with the first 200 rows. The rows are the values of
  ``M`` (with ``bound_lower``, ``bound_upper``, ``ci_lower`` and ``ci_upper``, or
  the columns of the ``power_by_M`` table), the event-time horizons the Hausman
  pretest compares (``relative_period``, ``es_all``, ``es_post``, ``delta``; no
  ``grid`` when the pretest is inconclusive), or the placebo tests (``key``,
  ``test_type``, ``placebo_effect``, ``original_effect``, ``se``, ``t_stat``,
  ``p_value``, ``conf_int_lower``, ``conf_int_upper``, ``is_significant``,
  ``error_type``). A placebo test that failed keeps only the type of its error,
  since the message can quote values from the data. The units a fake-group test
  used (``fake_group``) are not in the result; the ``fake_treated_units`` or
  ``fake_treatment_group`` argument is recorded like any other. What ``se`` and the interval
  mean depends on the test: for ``fake_timing`` and ``fake_group`` they are those
  of the placebo fit; for ``permutation``, the standard deviation and percentiles
  of the permuted estimates (the null distribution, not an interval for the
  effect); for ``leave_one_out``, the spread of the estimates across the omitted
  units, and an interval built from it, which measures sensitivity and not
  sampling uncertainty.

A fit that raises is recorded with ``status="error"``, and its exception is
re-raised unchanged. A call that Python rejects before ``fit`` runs (a missing
required argument, for example) is not a fit and leaves no entry. The entry keeps the exception's message, which can quote
values from the data (a unit identifier, for example): read an export before
sharing it. The files of a project ledger hold only the exception's type. If the ledger itself fails to record part of a call, the
fit is unaffected: the entry carries ``recorder_error`` and one warning is
issued. If it cannot record the call at all, there is no entry, and the
"recorder errors" count in :meth:`~diff_diff.FitLedger.summary` (kept in the
export header) shows it.

Non-finite numbers are stored in the JSON-safe form ``{"$float": "nan"}``
(and ``"inf"``, ``"-inf"``); ``to_dataframe`` turns them back into floats. It has
``fields`` in the column ``result_fields``, and ``coefficients`` and ``grid`` in
columns of their own. ``python -m diff_diff ledger show`` prints ``source`` after
the class when it is not ``fit``:
``DifferenceInDifferences (run_placebo_test)``.

What is not recorded
--------------------

- Fits the library makes on its own: bootstrap and jackknife refits, the
  replicates of ``diagnose_design`` and ``simulate_power``, the fits inside a
  robustness helper (the helper's call is the entry, see above), and the checks
  that ``DiagnosticReport`` and ``BusinessReport`` run.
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
- On Python 3.11 (and wherever the ledger falls back to wrapping, see
  below): a bound method saved before the block (``f = est.fit``; the result of
  a saved ``a = results.aggregate`` is not traced).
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
- For a ``with`` ledger, fits in a thread or context that does not inherit it.
  The ledger lives in a ``contextvars.ContextVar``: ``contextvars.copy_context()``,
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
every recorded fit (once, also when two ledgers record it), unused columns
included: about 2 ms at 10,000 rows and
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
starts, or a ledger opens or closes, whichever comes first. In a process that
records to a project, it stays on until the process ends.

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

**Python 3.11.** While a ledger is open anywhere in the process, each
estimator's ``fit`` that is a plain function, and ``LinearRegression.fit``, is
wrapped, in every thread, whether or not that thread records. So is the
``aggregate`` method that the staggered results classes share
(``CallawaySantAnnaResults.aggregate`` and the like).

**Wrapped fit methods.** A wrapped ``fit`` is called through extra frames in
``diff_diff/fit_ledger.py``, directly above it: two while the call is being
recorded or counted past the entry limit, one otherwise. A wrapped ``aggregate``
is called through one. A warning's ``stacklevel`` counts frames up from
where it is raised, so a count that crosses them lands that many frames short
of where it lands without a ledger:

- a count that ends on one of them attributes the warning to
  ``diff_diff/fit_ledger.py`` instead of your code. Most often that is
  ``stacklevel=2`` in a wrapped ``fit`` itself, a library ``fit`` that your
  subclass's ``fit`` calls (``super().fit(...)``) included where library
  classes are wrapped too, or a warning that ``aggregate()`` raises for its
  caller (``stacklevel=2`` inside it, or a helper's larger count, such as the
  cluster-jackknife caveats of ``CallawaySantAnnaResults.aggregate``);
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

In a process that records to a project, all of this applies from the import of
diff-diff to the end of the process wherever ``fit`` is wrapped, and the line on
stderr says so in place of the warning described next.

Otherwise, opening a ledger when no other ledger is open issues one ``UserWarning`` that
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
original). That warning never stops the fit, even when warnings are errors. An
``aggregate`` method saved inside the block (``a = results.aggregate``) also
keeps its wrapper, and its extra frame, after the last ledger closes, without
that warning; look it up again to call the original.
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
   :members: entries, entry_for, report, to_dataframe, to_dict, to_json, from_json, verify, summary, project_on, project_off, from_project
   :no-index:
