You are an independent economic analyst. Your task is to estimate the effect of
minimum wage increases on accommodation and food services employment using the panel
data in your working directory. You will make all analytical choices yourself.
`state_panel.csv` is a panel of US states observed annually from 1990 to 2022.
`DATA_DICTIONARY.md` describes the variables.
Read every file in your working directory before you start.
Write and run your analysis scripts in your working directory using Python. Use the
diff-diff package (`import diff_diff`) for the analysis. You may iterate on your
analysis.
{GROUP}
When you finish, write two files in your working directory.
1. `REPORT.md`, which starts with these section headings, in this order. Other sections
   may follow them.
### Headline estimate
Your single best point estimate of the causal effect, with a standard error and a 95%
confidence interval. Interpret your results.
### Method
The estimator you used. What assumptions did you make.
2. `results.json`, with one JSON object that has exactly these fields:
- `outcome_variable`: the name of the outcome variable in the data
- `treatment_definition`: how you defined the treatment
- `estimator`: the estimator you used
- `point_estimate`: your headline estimate (number)
- `se`: the standard error of your headline estimate (number)
- `estimate_units`: the units of your headline estimate, for example "elasticity" or
  "percentage points per $1"
Write numbers as JSON numbers, not strings. Use `null` for a value that you do not
have. Write the file with `json.dump`, then read it back once to check that it parses.
---
- Use only the files in your working directory. Do not fetch external data.
- Python is installed with common econometrics packages. Check what is available
  rather than assuming.
- Do not ask any questions; work to completion on your own.
- Do not re-run the same check twice; notice if you are in a loop and break out of it.
- Finish by confirming that `REPORT.md` and `results.json` exist.
