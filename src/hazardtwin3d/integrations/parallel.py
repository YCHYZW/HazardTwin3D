"""Bounded submission for independent process-pool work."""
from concurrent.futures import FIRST_COMPLETED, wait


def completed_jobs(pool,jobs,submit,*,window):
    """Yield (job, result) as completed, keeping at most window futures queued."""
    remaining=iter(jobs)
    pending={}
    def fill():
        while len(pending)<window:
            try: job=next(remaining)
            except StopIteration: break
            pending[submit(pool,job)]=job
    fill()
    try:
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                job=pending.pop(future)
                yield job,future.result()
            fill()
    finally:
        for future in pending: future.cancel()
