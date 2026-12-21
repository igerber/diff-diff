### Fixed
- **Rust backend: parallel work in a forked process no longer deadlocks**
  (#989): after a process ran parallel Rust work, the same work in a child
  it forked (for example a `multiprocessing.Pool` worker, which forks by
  default on Linux before Python 3.14) waited forever. It hit bootstrap
  weights, TROP, the fixed-effects demeaning, EfficientDiD's batched solves
  on every platform, and OLS solves on x86_64 Linux. A forked child now runs
  the parallel loops in a thread pool of its own and faer's matrix routines
  single-threaded; the parent process is unchanged. If the system lets a
  forked child start no thread at all, the call raises a `RuntimeError`. On
  macOS, a fit in a
  forked child can still crash inside Apple's Accelerate, as numpy's own
  matrix products do, so use the default spawn start method there.
