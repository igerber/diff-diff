Visualization
=============

Plotting functions for DiD results visualization.

.. module:: diff_diff.visualization

plot_event_study
----------------

Create publication-ready event study coefficient plots.

.. autofunction:: diff_diff.plot_event_study

Example
~~~~~~~

.. code-block:: python

   from diff_diff import TwoWayFixedEffects, plot_event_study

   # Fit an event study (TwoWayFixedEffects event-study mode)
   model = TwoWayFixedEffects()
   results = model.fit(data, outcome='y', treatment='treated',
                       unit='unit_id', event_study=True, time='period',
                       post_periods=[3, 4, 5], reference_period=2)

   # Create plot
   ax = plot_event_study(results)
   ax.figure.savefig('event_study.png', dpi=300, bbox_inches='tight')

For an estimator with post-fit aggregation, plot the event-study container:

.. code-block:: python

   from diff_diff import CallawaySantAnna, WooldridgeDiD, plot_event_study

   cs = CallawaySantAnna().fit(data, outcome='y', unit='unit_id',
                               time='period', first_treat='first_treat')
   plot_event_study(cs.aggregate('event_study'))

   # WooldridgeDiD.aggregate() returns the results object itself, which
   # plot_event_study accepts once the event study has been aggregated
   etwfe = WooldridgeDiD().fit(data, outcome='y', unit='unit_id',
                               time='period', first_treat='first_treat')
   plot_event_study(etwfe.aggregate('event_study'))

The plot draws the intervals that the fit stored, at the level of the fit. To
change the level, fit the estimator with another ``alpha``.

For an ``LWDiD`` fit, ``plot_event_study(results)`` shows the same reference
periods as ``plot_event_study(results.aggregate('event_study'))``. Hollow
markers at zero identify the reference periods, including both periods
when ``rolling="detrend"`` and both are present in the data.

plot_group_effects
------------------

Visualize treatment effects by cohort.

.. autofunction:: diff_diff.plot_group_effects

Example
~~~~~~~

.. code-block:: python

   from diff_diff import CallawaySantAnna, plot_group_effects

   cs = CallawaySantAnna()
   results = cs.fit(data, outcome='y', unit='unit_id',
                    time='period', first_treat='first_treat')

   # Plot effects by treatment cohort
   ax = plot_group_effects(results)

plot_sensitivity
----------------

Plot Honest DiD sensitivity analysis results.

.. autofunction:: diff_diff.plot_sensitivity

Example
~~~~~~~

.. code-block:: python

   from diff_diff import HonestDiD, plot_sensitivity

   honest = HonestDiD(method='relative_magnitude', M=1.0)
   sensitivity = honest.sensitivity_analysis(
       results,
       M_grid=[0, 0.5, 1.0, 1.5, 2.0]
   )

   ax = plot_sensitivity(sensitivity)

plot_honest_event_study
-----------------------

Event study plot with the standard confidence interval of each period. By default it
shows the robust confidence interval of the ``HonestDiD`` fit once, beside the periods,
at its target: the average post-treatment effect unless ``l_vec`` says otherwise. After
``HonestDiD.fit(..., event_study=True)`` it draws the finite robust interval of each
post-period at that period instead. These are pointwise, not simultaneous, and those of
``method="combined"`` have no coverage guarantee.

.. autofunction:: diff_diff.plot_honest_event_study

Example
~~~~~~~

.. code-block:: python

   from diff_diff import HonestDiD, plot_honest_event_study

   honest = HonestDiD(method='relative_magnitude', M=1.0)
   bounds = honest.fit(event_study_results)

   ax = plot_honest_event_study(bounds)

   # One robust interval per post-period
   bounds = honest.fit(event_study_results, event_study=True)
   ax = plot_honest_event_study(bounds)

plot_synth_weights
------------------

Visualize synthetic control unit or time weights.

.. autofunction:: diff_diff.plot_synth_weights

Example
~~~~~~~

.. code-block:: python

   from diff_diff import plot_synth_weights

   # Plot from a weights dictionary
   weights = {"unit_A": 0.40, "unit_B": 0.30, "unit_C": 0.20, "unit_D": 0.10}
   ax = plot_synth_weights(weights=weights)

   # Or from SyntheticDiD results:
   # ax = plot_synth_weights(results)
   # ax = plot_synth_weights(results, weight_type='time')

plot_staircase
--------------

Visualize treatment adoption timing in staggered designs.

.. autofunction:: diff_diff.plot_staircase

Example
~~~~~~~

.. code-block:: python

   from diff_diff import CallawaySantAnna, plot_staircase

   cs = CallawaySantAnna()
   results = cs.fit(data, outcome='y', unit='unit_id',
                    time='period', first_treat='first_treat')

   # Staircase plot from results
   ax = plot_staircase(results)

   # Or from raw panel data
   ax = plot_staircase(data=data, unit='unit_id', time='period',
                       first_treat='first_treat')

plot_dose_response
------------------

Visualize dose-response curves from continuous DiD.

.. autofunction:: diff_diff.plot_dose_response

Example
~~~~~~~

.. code-block:: python

   import pandas as pd
   from diff_diff import plot_dose_response

   # Plot from a DataFrame with dose-response data
   dr_data = pd.DataFrame({
       'dose': [1, 2, 3, 4, 5],
       'effect': [0.1, 0.3, 0.5, 0.4, 0.3],
       'se': [0.05, 0.06, 0.07, 0.08, 0.09],
   })
   ax = plot_dose_response(data=dr_data)

   # Or from ContinuousDiD results:
   # ax = plot_dose_response(results, target='att')
   # ax = plot_dose_response(results, target='acrt')

plot_group_time_heatmap
-----------------------

Heatmap of group-time treatment effects.

.. autofunction:: diff_diff.plot_group_time_heatmap

Example
~~~~~~~

.. code-block:: python

   from diff_diff import CallawaySantAnna, plot_group_time_heatmap

   cs = CallawaySantAnna()
   results = cs.fit(data, outcome='y', unit='unit_id',
                    time='period', first_treat='first_treat')

   # Heatmap of ATT(g,t)
   ax = plot_group_time_heatmap(results)

   # Grey out non-significant cells
   ax = plot_group_time_heatmap(results, mask_insignificant=True)

plot_bacon
----------

Visualize Goodman-Bacon decomposition results.

.. seealso::

   :func:`diff_diff.plot_twfe_weights` renders the implicit ATT(g, t) weights
   and their covariate balance. It is documented on its own page,
   :doc:`twfe_weights`, and supports the same ``backend=`` options.

.. autofunction:: diff_diff.plot_bacon

Example
~~~~~~~

.. code-block:: python

   from diff_diff import BaconDecomposition, plot_bacon

   bd = BaconDecomposition()
   results = bd.fit(data, outcome='y', unit='unit_id',
                    time='period', first_treat='first_treat')

   # Scatter of 2x2 comparisons by weight, colored by comparison type
   ax = plot_bacon(results)

Plotly Backend
--------------

All visualization functions support an interactive plotly backend via the
``backend`` parameter:

.. code-block:: python

   # Interactive event study
   fig = plot_event_study(results, backend='plotly')

   # Interactive dose-response curve
   fig = plot_dose_response(results, backend='plotly')

Install plotly with: ``pip install diff-diff[plotly]``
