### Internal
- **CI's AI review on pull requests from forks**: a maintainer starts it with the comment `/ai-review <commit>`,
  and it is posted on the contributor's pull request, so `/contrib-pr` no longer needs a mirror PR. The job that
  reads the pull request can no longer write to GitHub, for any pull request; a second job posts the review.
