//! Parallel work that survives `fork()`.
//!
//! rayon's global thread pool, which faer and this crate's parallel loops use,
//! does not survive `fork()`: a forked child inherits the pool's state but not
//! its threads, so its first parallel call waits forever (issue #989; on x86_64
//! faer's matrix multiply reaches the pool even for small designs). The process
//! that first calls into the backend keeps rayon's global pool and faer's
//! default parallelism, unchanged. A forked child is recognised by its process
//! id: there faer runs sequentially, and this crate's parallel loops run in a
//! pool the child builds for itself.

use pyo3::exceptions::PyRuntimeError;
use pyo3::PyResult;
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

/// Process id of the first call into the backend (0 until then).
static HOME_PID: AtomicU32 = AtomicU32::new(0);

struct ChildPool {
    pid: u32,
    pool: ThreadPool,
}

/// The pool of the current forked process, or of the process it was forked
/// from, whose threads do not exist here.
static CHILD_POOL: AtomicPtr<ChildPool> = AtomicPtr::new(ptr::null_mut());

fn forked(pid: u32) -> bool {
    match HOME_PID.compare_exchange(0, pid, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => false,
        Err(home) => home != pid,
    }
}

/// Call first in every entry point. In a forked child, faer runs
/// sequentially from then on, so it never reaches rayon's global pool.
pub(crate) fn prepare() {
    if forked(std::process::id()) {
        faer::set_global_parallelism(faer::Par::Seq);
    }
}

/// Call instead of `prepare()` first in every entry point that runs a rayon
/// loop, with the GIL held. In a forked child it also starts the child's own
/// pool: if not even one thread can start, the call fails with a
/// `RuntimeError` instead of panicking later.
pub(crate) fn prepare_parallel() -> PyResult<()> {
    prepare();
    let pid = std::process::id();
    if forked(pid) {
        child_pool(pid).map_err(|error| {
            PyRuntimeError::new_err(format!(
                "diff-diff could not start threads in this forked process ({error}); \
                 use the spawn start method, or set DIFF_DIFF_BACKEND=python"
            ))
        })?;
    }
    Ok(())
}

/// Run work that uses rayon: on rayon's global pool in the process that first
/// called into the backend, and on its own pool in a forked child.
pub(crate) fn install<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    let pid = std::process::id();
    if !forked(pid) {
        return work();
    }
    // `prepare_parallel()` has already started this process's pool.
    child_pool(pid)
        .expect("diff-diff could not start threads in a forked process")
        .install(work)
}

/// A pool with as many threads as rayon would choose, or fewer if the system
/// will not start that many.
fn build() -> Result<ThreadPool, ThreadPoolBuildError> {
    let mut built = ThreadPoolBuilder::new().build();
    // At least 2, so that the halving always ends with a one-thread attempt.
    let mut threads = std::thread::available_parallelism().map_or(2, |n| n.get().max(2));
    while built.is_err() && threads > 1 {
        threads /= 2;
        built = ThreadPoolBuilder::new().num_threads(threads).build();
    }
    built
}

fn child_pool(pid: u32) -> Result<&'static ThreadPool, ThreadPoolBuildError> {
    loop {
        let current = CHILD_POOL.load(Ordering::Acquire);
        // SAFETY: a pool stored here is never freed (see below).
        if let Some(owned) = unsafe { current.as_ref() } {
            if owned.pid == pid {
                return Ok(&owned.pool);
            }
        }
        let fresh = Box::into_raw(Box::new(ChildPool {
            pid,
            pool: build()?,
        }));
        match CHILD_POOL.compare_exchange(current, fresh, Ordering::AcqRel, Ordering::Acquire) {
            // A pool this replaces belongs to a process this one was forked
            // from. Its threads do not exist here, so it is never dropped.
            // SAFETY: `fresh` was just stored and is never freed.
            Ok(_) => return Ok(unsafe { &(*fresh).pool }),
            // Another thread of this process stored a pool first: use that.
            // SAFETY: `fresh` was never shared.
            Err(_) => drop(unsafe { Box::from_raw(fresh) }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn install_runs_parallel_work() {
        prepare_parallel().unwrap();
        let total: u64 = install(|| (0..1000u64).into_par_iter().sum());
        assert_eq!(total, 499_500);
    }
}
