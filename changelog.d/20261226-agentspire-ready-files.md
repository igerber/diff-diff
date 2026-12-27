### Internal
- **AgentSpire sees when a PR is ready for the maintainer's label**: `pr_review_watch.py ready` records locally that a
  commit's CI review has been ruled on, with the review's verdict and, unless it is "Looks good", the reason; a push, a
  retarget or a newer review cancels the record. `watch` also says locally that it is running. Neither changes anything
  on GitHub.
