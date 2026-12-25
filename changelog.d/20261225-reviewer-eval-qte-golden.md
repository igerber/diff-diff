### Internal
- **Reviewer evaluation**: the harness leaves `benchmarks/data/qte_golden.json` out of the review prompt's
  diff, as CI's AI review does, and a test keeps the two lists of excluded files the same.
