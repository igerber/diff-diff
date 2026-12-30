Utilities
=========

Statistical utilities for parallel trends testing, robust standard errors,
and bootstrap inference.

.. module:: diff_diff.utils

Parallel Trends Testing
-----------------------

check_parallel_trends
~~~~~~~~~~~~~~~~~~~~~

Test whether the two groups have the same linear trend before treatment. Pass ``unit`` for
panel data; for repeated cross-sections leave it out. Pass ``cluster`` as well if your main fit
is clustered above the unit, for example counties by state.

.. autofunction:: diff_diff.check_parallel_trends

Example
^^^^^^^

.. code-block:: python

   from diff_diff import check_parallel_trends

   result = check_parallel_trends(
       data,
       outcome='y',
       time='period',
       treatment_group='treated',
       pre_periods=[0, 1, 2, 3],
       unit='unit'  # panel data only
   )

   print(f"t-statistic: {result['t_statistic']:.3f}")
   print(f"p-value: {result['p_value']:.3f}")

   if result['parallel_trends_plausible'] is None:
       print("No test possible, see the warning")
   elif result['parallel_trends_plausible']:
       print("Cannot reject equal trends")
   else:
       print("Evidence against parallel trends")

check_parallel_trends_robust
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compare the distributions of the groups' outcome changes (Wasserstein and Kolmogorov-Smirnov
distance), with p-values from shuffling the group labels over whole units. The p-values need
``unit``.

.. autofunction:: diff_diff.check_parallel_trends_robust

equivalence_test_trends
~~~~~~~~~~~~~~~~~~~~~~~

Test whether the difference in trends is smaller than a margin (TOST procedure).

.. autofunction:: diff_diff.equivalence_test_trends

Example
^^^^^^^

.. code-block:: python

   from diff_diff import equivalence_test_trends

   # Test if the difference in trends is smaller than a margin
   result = equivalence_test_trends(
       data,
       outcome='y',
       time='period',
       treatment_group='treated',
       pre_periods=[0, 1, 2, 3],
       unit='unit',  # panel data only
       equivalence_margin=0.5  # largest negligible difference in trends per period
   )

   if result['equivalent']:
       print("The difference in trends is smaller than the margin")

Wild Cluster Bootstrap
----------------------

wild_bootstrap_se
~~~~~~~~~~~~~~~~~

Compute wild cluster bootstrap standard errors.

.. autofunction:: diff_diff.wild_bootstrap_se

Example
^^^^^^^

.. code-block:: python

   from diff_diff import DifferenceInDifferences, generate_did_data

   panel = generate_did_data(n_units=200, n_periods=10, treatment_effect=2.0)

   # Use wild bootstrap via the estimator's inference parameter (recommended)
   did = DifferenceInDifferences(inference='wild_bootstrap', n_bootstrap=999,
                                  cluster='unit')
   results = did.fit(panel, outcome='outcome', treatment='treated',
                     post='post')

   print(f"Bootstrap SE: {results.se:.3f}")
   print(f"Bootstrap 95% CI: [{results.conf_int[0]:.3f}, {results.conf_int[1]:.3f}]")

.. note::

   ``wild_bootstrap_se()`` is a low-level function that operates on numpy arrays
   (X, y, residuals, cluster_ids). For most users, the estimator-level
   ``inference='wild_bootstrap'`` parameter shown above is more convenient.
   Its ``X`` must hold every regressor, fixed-effect dummies included. With data demeaned by a
   fixed effect instead, the p-value and interval are wrong unless every level of the effect lies
   inside one cluster. The estimators handle absorbed effects themselves.
   It cannot tell when the treated or the comparison side is a single cluster. The bootstrap does
   not help there; the estimators then report NaN inference.

WildBootstrapResults
~~~~~~~~~~~~~~~~~~~~

Container for wild bootstrap results.

.. autoclass:: diff_diff.WildBootstrapResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Weight Types
^^^^^^^^^^^^

The wild bootstrap supports several weight distributions:

- ``'rademacher'``: ±1 with equal probability (default, good general choice)
- ``'mammen'``: Two-point distribution matching higher moments
- ``'webb'``: Six-point distribution, better for few clusters

.. code-block:: python

   # Using different weight types (low-level array API)
   # wild_bootstrap_se(X, y, residuals, cluster_ids, coefficient_index, ...)
   boot_rad = wild_bootstrap_se(X, y, resid, clusters, 0, weight_type='rademacher')
   boot_webb = wild_bootstrap_se(X, y, resid, clusters, 0, weight_type='webb')
   boot_mammen = wild_bootstrap_se(X, y, resid, clusters, 0, weight_type='mammen')

Recommendation
^^^^^^^^^^^^^^

- Use ``'rademacher'`` (default) for most cases
- Use ``'webb'`` when you have fewer than 10 clusters
- The ``n_bootstrap`` should typically be at least 999 for reliable inference
