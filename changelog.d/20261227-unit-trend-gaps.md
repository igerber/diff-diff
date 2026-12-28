### Fixed
- **`check_parallel_trends_robust` and `equivalence_test_trends` with `unit=`** could compare
  two-year changes in one group with annual changes in the other. Both now use consecutive
  periods shared by the groups, skip units missing either endpoint and warn when an interval
  has changes in only one group (#1200).
