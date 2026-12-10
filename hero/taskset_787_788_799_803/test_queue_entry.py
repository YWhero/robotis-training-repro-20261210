"""Focused regression checks for the queue's transient receipt-write retry."""

import errno
import json
from pathlib import Path
import tempfile
import unittest

from common import write
from queue_entry import retry_queue_write


class QueueReceiptRetryTest(unittest.TestCase):
    def test_enospc_and_edquot_retry_then_atomically_replace_receipt(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            receipt = Path(directory) / "queue_status.json"
            write(receipt, {"phase": "waiting"})
            attempts = []
            sleeps = []

            def transient_writer(path, value):
                attempts.append(None)
                if len(attempts) <= 2:
                    raise OSError([errno.ENOSPC, errno.EDQUOT][len(attempts) - 1], "transient")
                write(path, value)

            retry_queue_write(receipt, {"phase": "ready"}, writer=transient_writer,
                              sleep=sleeps.append)
            self.assertEqual(len(attempts), 3)
            self.assertEqual(sleeps, [30, 60])
            self.assertEqual(json.loads(receipt.read_text()), {"phase": "ready"})

    def test_unrelated_write_error_fails_closed_without_sleep(self):
        def denied(_path, _value):
            raise OSError(errno.EACCES, "denied")

        sleeps = []
        with self.assertRaises(OSError) as raised:
            retry_queue_write("queue_status.json", {}, writer=denied, sleep=sleeps.append)
        self.assertEqual(raised.exception.errno, errno.EACCES)
        self.assertEqual(sleeps, [])


if __name__ == "__main__":
    unittest.main()
