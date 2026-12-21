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

use rayon::{ThreadPool, ThreadPoolBuilder};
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

/// Call first in every entry point. In a forked child, faer runs sequentially
/// from then on, so it never reaches rayon's global pool.
pub(crate) fn prepare() {
    if forked(std::process::id()) {
        faer::set_global_parallelism(faer::Par::Seq);
    }
}

/// Run work that uses rayon: on rayon's global pool in the process that first
/// called into the backend, and on its own pool in a forked child.
pub(crate) fn install<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    let pid = std::process::id();
    if !forked(pid) {
        return work();
    }
    faer::set_global_parallelism(faer::Par::Seq);
    child_pool(pid).install(work)
}

fn child_pool(pid: u32) -> &'static ThreadPool {
    loop {
        let current = CHILD_POOL.load(Ordering::Acquire);
        // SAFETY: a pool stored here is never freed (see below).
        if let Some(owned) = unsafe { current.as_ref() } {
            if owned.pid == pid {
                return &owned.pool;
            }
        }
        let pool = ThreadPoolBuilder::new()
            .build()
            .expect("diff-diff could not start threads in a forked process");
        let fresh = Box::into_raw(Box::new(ChildPool { pid, pool }));
        match CHILD_POOL.compare_exchange(current, fresh, Ordering::AcqRel, Ordering::Acquire) {
            // A pool this replaces belongs to a process this one was forked
            // from. Its threads do not exist here, so it is never dropped.
            // SAFETY: `fresh` was just stored and is never freed.
            Ok(_) => return unsafe { &(*fresh).pool },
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
        prepare();
        let total: u64 = install(|| (0..1000u64).into_par_iter().sum());
        assert_eq!(total, 499_500);
    }
}
