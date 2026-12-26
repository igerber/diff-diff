### Fixed
- **`SyntheticDiD` `post_periods` canonicalization and suffix validation**:
  `SyntheticDiD.fit()` now deduplicates `post_periods`, sorts values by the
  time axis, and raises `ValueError` if they do not form a contiguous suffix
  of the observed periods, matching `SyntheticControl`. Previously a repeated
  period was counted twice and an omitted treated period silently shifted into
  the pre-treatment block. The docstring notes that a suffix starting after the
  true start of treatment cannot be detected from an ever-treated indicator.
  (#1201)
