### Internal
- **CI: an uneven split of the pure Python fallback warns instead of failing the nightly**: the
  two halves run on different machines, and GitHub's differ in speed by a factor of 2 or more, so
  an even split could exceed the 65% limit and turn the nightly red. Missing or unreadable timings
  still fail it.
