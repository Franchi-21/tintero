"""CPU checks for the native speculative benchmark protocol and timing."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ik2_spec_sweep import measure, references, wave


def server(reply):
    return SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(reply))


class SweepTests(unittest.TestCase):
    def test_interleaved(self):
        p = server("PP 1 1 1\nT 2 7\nT 1 3\nT 2 8\nDONE 2 2 1 0 0 length\n"
                   "T 1 4\nDONE 1 2 1 0 0 length\n")
        args = SimpleNamespace(tokens=2, width=8, count=2, draft="mtp", draft_width=5)
        with patch("ik2_spec_sweep.perf_counter", side_effect=range(8)), patch("sys.stdout", new=io.StringIO()) as out:
            measure(p, args, [[12], [13]], 2, [[3, 4], [7, 9]])
        row = json.loads(out.getvalue())
        self.assertEqual(row["draft_width"], 5)
        self.assertEqual(row["mismatches"], [1])
        self.assertEqual(row["ids"], [[3, 4], [7, 8]])
        self.assertEqual(row["aggregate_tok_s"], 4 / 7)
        self.assertEqual(row["median_ttft_ms"], 2500)
        self.assertAlmostEqual(row["median_decode_tok_s"], (1 / 3 + 1 / 4) / 2)
        self.assertIn("rid=2 13", p.stdin.getvalue())

    def test_references(self):
        args = SimpleNamespace(tokens=2, width=2, count=2)
        row = dict(width=2, concurrency=1, ids=[[3, 4], [7, 8]], draft=None, tokens=2)
        other = dict(row, concurrency=2, ids=[[3, 5], [7, 9]])
        self.assertEqual(references([row, other], args)[2], other["ids"])
        self.assertEqual(references([dict(row, width=1)], args)[2], row["ids"])
        with self.assertRaises(ValueError):
            references([row], args)

    def test_single(self):
        p = server("T 3\nT 4\nDONE 2 1 0 0 length\n")
        self.assertEqual(list(wave(p, False, [[5]], 2))[0]["ids"], [3, 4])
        self.assertNotIn("rid=", p.stdin.getvalue())

    def test_reject_invalid_run(self):
        for reply in ("ERR 1 failed\n", "T 2 42\n", "T 1 42\nDONE 1 1 1 0 0 stop\n"):
            with self.subTest(reply=reply), self.assertRaises(RuntimeError):
                list(wave(server(reply), True, [[5]], 2))


if __name__ == "__main__":
    unittest.main()
