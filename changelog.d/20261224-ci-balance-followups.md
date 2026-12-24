### Internal
- **Fallback balance check loosened, release check reads the lane**: the nightly's balance
  check now flags an uneven split when one fallback half takes more than 65% of the time
  (was 60%); runner speed alone moved the share by several points between runs. Runs of
  the test workflow started by hand show their lane in the title
  (`Rust Backend Tests (lane full)`), and the release check in `/bump-version` requires
  that title, so a run with `-f lane=pr` no longer passes it. The shard tests in
  `tests/test_ci_test_halves.py` now fail when pytest's collection fails, instead of
  comparing two empty results.
