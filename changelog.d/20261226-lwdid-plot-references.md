### Fixed
- **`plot_event_study` omitted reference periods when passed an `LWDiD` fit
  directly.** It now marks the same reference periods at zero as the
  event-study table, including both references for detrending. Fixes #1198.
