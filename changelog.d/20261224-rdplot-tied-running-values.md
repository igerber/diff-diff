### Fixed
- **RDPlot spacings selectors** now break ties in the running variable by
  ascending outcome. Shuffling rows with tied running values could change
  the adjacent outcome differences and selected bin counts (#1067).
  To reproduce R's file order or previous results, use `ties="input"`.
