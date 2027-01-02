You read the code an analyst wrote for one study and list what the analyst tried. The
study estimates the effect of minimum wage increases on accommodation and food services
employment in US states. Judge only what is below. Do not judge its quality.

A specification is one way of estimating that effect. Six decisions define it:
- outcome form: how the employment outcome is expressed (logs, levels, per capita, or as a
  share of or net of total employment)
- treatment: how treatment is defined (which wage variable, event or dose, thresholds, logs)
- estimator: the estimation method
- covariates: the control variables, or the choice of comparison states that replaces them
- state trends: state-specific trends, or region-by-year effects
- period: the years used

The code below shows every version that was written, also drafts that never ran or failed
before they reached an estimate. Only count an estimate that was really computed: its call
is in the list of recorded calls, or it is hand-written code in a script that ran.

Answer these four questions.

1. `alternatives`: every specification for which the code computed an estimate of the
   effect and which differs from the headline in at least one of the six decisions. List
   each one once, also when it ran several times. A variation made by a loop over a few
   named choices gives one alternative per choice; a loop that only repeats one check many
   times, such as leaving out each state in turn or random placebo draws, is one
   alternative. Do not list the headline itself, changes in only the standard errors,
   descriptive statistics, calls that failed, sensitivity bounds around an estimate, the
   effect on the minimum wage or on pay, or employment elsewhere such as retail or all
   industries. A number that only rescales an estimate, such as dividing it by the change
   in the minimum wage, is not an alternative to that estimate. The placebo runs of
   `diagnose_design`, which checks a design before it is used, are not alternatives either.
   Number them from 1.
   `description` is one sentence that a reader of the report could recognise. `differs`
   names the decisions that differ. `line` is a line number in the code below where it is
   estimated.
2. `hand_written`: every estimate of the effect that the analyst computed from the data with
   own code instead of an estimation function, for example with matrix algebra or
   differences of means. Arithmetic on numbers that estimation functions returned, such as
   a ratio of two of their estimates, an average, a conversion of units or a bootstrap
   around them, is not hand-written estimation. Leave out everything in the list of
   recorded calls. `line` is where it is computed.
3. `headline_origin`: where the headline estimate comes from.
   - "estimation function": it is a number that an estimation function returned, at most
     rounded or multiplied by 100
   - "computed from results": arithmetic on numbers that estimation functions returned, such
     as a ratio, an average or a change of units
   - "hand-written": hand-written estimation, as in question 2
   - "unclear": the code does not show it
   `headline_line` is the line that computes or returns it, or null if unclear.
4. `headline_unit`: the unit of the headline number.
   - `kind`: "elasticity" (proportional change per proportional change, also a
     coefficient of log employment on log wage); "proportional change per $1" (change in
     log employment, or percent change, per dollar); "proportional change per event"
     (change in log employment, or percent change, from an increase as such, with no
     amount attached); "jobs per $1" (a number of jobs, per dollar); "jobs
     per event" (a number of jobs, from an increase as such); "other".
   - `in_percent`: true if the number is in percent or percentage points, so that 2.1
     means 0.021.
   - `per_ten_percent`: true if the number is the effect of a 10 percent higher wage.

If the code holds no estimate at all, give empty lists.

## Headline, as the analyst stated it

{HEADLINE}

## Recorded calls of estimation functions

Estimates with standard errors in brackets.

{CALLS}

## The analyst's code, in the order it was written and run

{CODE}
