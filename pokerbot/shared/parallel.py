"""Runs one job many times on several processors."""

from multiprocessing import get_all_start_methods, get_context

_job = None


def _start(job):
    global _job
    _job = job


def _run(index):
    return _job(index)


def run_parallel(job, count: int, workers: int) -> list:
    """[job(0), job(1), ...], computed by forked processes that share the loaded strategy.

    Windows cannot fork, so there one process does all the work.
    """
    if workers <= 1 or "fork" not in get_all_start_methods():
        return [job(i) for i in range(count)]
    # `job` is inherited by the fork, so it does not need to be picklable.
    with get_context("fork").Pool(workers, _start, (job,)) as pool:
        return pool.map(_run, range(count), chunksize=max(1, min(64, count // (4 * workers))))
