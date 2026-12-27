### Internal
- **AI review compares a branch with its merge base**: for a branch behind main, the CI review of our
  own pull requests listed everything merged since as removed by the PR. It now starts from where the
  branch left main, as it already did for pull requests from forks.
