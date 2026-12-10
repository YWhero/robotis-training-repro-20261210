"""Run the pinned Core queue with retry for transient status-write disk errors.

The queued training source remains covered by queue_plan.json.  This entrypoint
only changes how its small, atomic queue receipts are written when the shared
filesystem briefly runs out of space or quota.
"""

import errno
from pathlib import Path
import time

from common import write as atomic_write
import queued_run


RETRY_ERRNOS = {errno.ENOSPC, errno.EDQUOT}


def retry_queue_write(path, value, *, writer=atomic_write, sleep=time.sleep):
    """Wait for space without allowing the queue to advance on a missing receipt."""
    delay = 30
    while True:
        try:
            return writer(path, value)
        except OSError as error:
            if error.errno not in RETRY_ERRNOS:
                raise
            print(
                f"QUEUE_RECEIPT_WRITE_RETRY file={Path(path).name} "
                f"errno={error.errno} wait_seconds={delay}",
                flush=True,
            )
            sleep(delay)
            delay = min(delay * 2, 300)


def main():
    queued_run.write = retry_queue_write
    queued_run.main()


if __name__ == "__main__":
    main()
