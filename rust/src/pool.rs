//! Parallel work that survives `fork()`.
//!
//! rayon's global thread pool, which faer and this crate's parallel loops use,
//! does not survive `fork()`: a forked child inherits the pool's state but not
//! its threads, so its first parallel call waits forever (issue #989; on x86_64
//! faer's matrix multiply reaches the pool even for small designs). The process
//! that imports the backend keeps rayon's global pool and faer's default
//! parallelism, unchanged. A fork hook registered at import marks every forked
//! child (and drops its reference to any pool inherited from a parent): there
//! faer runs sequentially, and this crate's parallel loops run in a pool the
//! child builds for itself.

use pyo3::exceptions::PyRuntimeError;
use pyo3::PyResult;
use rayon::{ThreadBuilder, ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};
use std::io;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Set in every process forked from one that imported the backend.
static FORKED: AtomicBool = AtomicBool::new(false);

/// The pool this forked process built for itself (null until then).
static CHILD_POOL: AtomicPtr<ThreadPool> = AtomicPtr::new(ptr::null_mut());

/// Runs in the child of every `fork()`, before `fork()` returns there. Only
/// atomic stores, which are safe at that point. A pool built by a parent has
/// no threads here; it is forgotten, never dropped.
extern "C" fn mark_forked_child() {
    FORKED.store(true, Ordering::SeqCst);
    CHILD_POOL.store(ptr::null_mut(), Ordering::SeqCst);
}

#[cfg(unix)]
extern "C" {
    fn pthread_atfork(
        prepare: Option<extern "C" fn()>,
        parent: Option<extern "C" fn()>,
        child: Option<extern "C" fn()>,
    ) -> std::os::raw::c_int;
}

/// Called once when the module is imported, before any fork it must notice.
/// Without `fork()` (Windows) there is nothing to register.
pub(crate) fn register_fork_hook() -> PyResult<()> {
    #[cfg(unix)]
    {
        // SAFETY: registers a handler that only performs atomic stores.
        let failed = unsafe { pthread_atfork(None, None, Some(mark_forked_child)) };
        if failed != 0 {
            return Err(PyRuntimeError::new_err(
                "diff-diff could not register its fork handler",
            ));
        }
    }
    Ok(())
}

fn forked() -> bool {
    FORKED.load(Ordering::Acquire)
}

/// Call first in every entry point. In a forked child, faer runs
/// sequentially from then on, so it never reaches rayon's global pool.
pub(crate) fn prepare() {
    if forked() {
        faer::set_global_parallelism(faer::Par::Seq);
    }
}

/// Call instead of `prepare()` first in every entry point that runs a rayon
/// loop, with the GIL held. In a forked child it also starts the child's own
/// pool: if not even one thread can start, the call fails with a
/// `RuntimeError` instead of panicking later.
pub(crate) fn prepare_parallel() -> PyResult<()> {
    prepare();
    if forked() {
        child_pool().map_err(|error| {
            PyRuntimeError::new_err(format!(
                "diff-diff could not start threads in this forked process ({error}); \
                 use the spawn start method, or set DIFF_DIFF_BACKEND=python"
            ))
        })?;
    }
    Ok(())
}

/// Run work that uses rayon: on rayon's global pool in the process that
/// imported the backend, and on its own pool in a forked child.
pub(crate) fn install<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    if !forked() {
        return work();
    }
    // `prepare_parallel()` has already started this process's pool.
    child_pool()
        .expect("diff-diff could not start threads in a forked process")
        .install(work)
}

/// Starts one worker thread of a pool being built.
type Spawn = fn(ThreadBuilder) -> io::Result<JoinHandle<()>>;

fn spawn_thread(thread: ThreadBuilder) -> io::Result<JoinHandle<()>> {
    std::thread::Builder::new().spawn(move || thread.run())
}

/// A pool with `threads` threads (rayon's choice when `None`). If a thread
/// fails to start, rayon tells the ones already started to stop; they are
/// joined here, so a smaller retry finds their slots free again.
fn start(threads: Option<usize>, spawn: Spawn) -> Result<ThreadPool, ThreadPoolBuildError> {
    let started = Arc::new(Mutex::new(Vec::new()));
    let handles = Arc::clone(&started);
    let mut builder = ThreadPoolBuilder::new().spawn_handler(move |thread| {
        let handle = spawn(thread)?;
        handles
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(handle);
        Ok(())
    });
    if let Some(threads) = threads {
        builder = builder.num_threads(threads);
    }
    let built = builder.build();
    if built.is_err() {
        let stopped = std::mem::take(&mut *started.lock().unwrap_or_else(|e| e.into_inner()));
        for handle in stopped {
            let _ = handle.join();
        }
    }
    built
}

/// The thread count rayon chooses for a new pool, by its own rules
/// (rayon-core's `get_num_threads`): `RAYON_NUM_THREADS` when it is a number
/// (0 meaning the available parallelism), else a positive `RAYON_RS_NUM_CPUS`,
/// else the available parallelism.
fn rayon_threads() -> usize {
    threads_from(|name| std::env::var(name).ok())
}

fn threads_from(var: impl Fn(&str) -> Option<String>) -> usize {
    let available = || std::thread::available_parallelism().map_or(1, |n| n.get());
    let number = |name: &str| var(name).and_then(|value| value.parse::<usize>().ok());
    match number("RAYON_NUM_THREADS") {
        Some(0) => available(),
        Some(threads) => threads,
        None => match number("RAYON_RS_NUM_CPUS") {
            Some(threads) if threads > 0 => threads,
            _ => available(),
        },
    }
}

/// A pool of `threads` threads, or fewer if the system will not start that
/// many: half as many at each retry, down to one.
fn build(mut threads: usize, spawn: Spawn) -> Result<ThreadPool, ThreadPoolBuildError> {
    let mut built = start(Some(threads), spawn);
    while built.is_err() && threads > 1 {
        threads /= 2;
        built = start(Some(threads), spawn);
    }
    // A thread joined above can hold its slot under the system's thread limit
    // a moment longer (on Linux it is released after the join returns), so
    // the one-thread attempt is retried for about 100 ms before giving up.
    for _ in 0..10 {
        if built.is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        built = start(Some(1), spawn);
    }
    built
}

fn child_pool() -> Result<&'static ThreadPool, ThreadPoolBuildError> {
    let current = CHILD_POOL.load(Ordering::Acquire);
    // SAFETY: a pool stored here is never freed.
    if let Some(pool) = unsafe { current.as_ref() } {
        return Ok(pool);
    }
    let fresh = Box::into_raw(Box::new(build(rayon_threads(), spawn_thread)?));
    match CHILD_POOL.compare_exchange(ptr::null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire) {
        // SAFETY: `fresh` was just stored and is never freed.
        Ok(_) => Ok(unsafe { &*fresh }),
        Err(stored) => {
            // Another thread of this process stored a pool first: use that.
            // SAFETY: `fresh` was never shared; `stored` is never freed.
            drop(unsafe { Box::from_raw(fresh) });
            Ok(unsafe { &*stored })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn install_runs_parallel_work() {
        prepare_parallel().unwrap();
        let total: u64 = install(|| (0..1000u64).into_par_iter().sum());
        assert_eq!(total, 499_500);
    }

    /// At most one worker may run at a time, so a pool of more than one
    /// thread fails, and the one-thread retry works only once the worker
    /// started by the failed attempt has been joined.
    static LIVE: AtomicU32 = AtomicU32::new(0);

    fn spawn_one_at_a_time(thread: ThreadBuilder) -> io::Result<JoinHandle<()>> {
        if LIVE.fetch_add(1, Ordering::SeqCst) >= 1 {
            LIVE.fetch_sub(1, Ordering::SeqCst);
            return Err(io::Error::new(io::ErrorKind::WouldBlock, "thread limit"));
        }
        std::thread::Builder::new().spawn(move || {
            // Hold the slot a little after being told to stop, as a real
            // thread that is still exiting does.
            thread.run();
            std::thread::sleep(std::time::Duration::from_millis(50));
            LIVE.fetch_sub(1, Ordering::SeqCst);
        })
    }

    /// The second spawn fails (the two-thread start), and so does the third
    /// (the first one-thread start, as when a joined thread's slot is still
    /// held); the fourth succeeds.
    static SPAWNS: AtomicU32 = AtomicU32::new(0);

    fn fail_second_and_third(thread: ThreadBuilder) -> io::Result<JoinHandle<()>> {
        match SPAWNS.fetch_add(1, Ordering::SeqCst) {
            1 | 2 => Err(io::Error::new(io::ErrorKind::WouldBlock, "thread limit")),
            _ => spawn_thread(thread),
        }
    }

    #[test]
    fn the_thread_count_follows_rayon() {
        let available = std::thread::available_parallelism().map_or(1, |n| n.get());
        let count = |primary: Option<&str>, older: Option<&str>| {
            threads_from(|name| match name {
                "RAYON_NUM_THREADS" => primary.map(String::from),
                _ => older.map(String::from),
            })
        };
        assert_eq!(count(Some("3"), Some("2")), 3);
        assert_eq!(count(Some("0"), Some("2")), available);
        assert_eq!(count(Some("x"), Some("2")), 2);
        assert_eq!(count(None, Some("2")), 2);
        assert_eq!(count(None, Some("0")), available);
        assert_eq!(count(None, None), available);
    }

    #[test]
    fn a_failed_one_thread_start_is_retried() {
        let pool = build(2, fail_second_and_third).expect("a later one-thread start works");
        assert_eq!(SPAWNS.load(Ordering::SeqCst), 4);
        assert_eq!(pool.current_num_threads(), 1);
        let total: u64 = pool.install(|| (0..1000u64).into_par_iter().sum());
        assert_eq!(total, 499_500);
    }

    #[test]
    fn a_failed_start_frees_its_threads_before_a_smaller_retry() {
        assert!(start(Some(2), spawn_one_at_a_time).is_err());
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        let pool = build(2, spawn_one_at_a_time).expect("the one-thread retry starts");
        assert_eq!(pool.current_num_threads(), 1);
        let total: u64 = pool.install(|| (0..1000u64).into_par_iter().sum());
        assert_eq!(total, 499_500);
    }
}
