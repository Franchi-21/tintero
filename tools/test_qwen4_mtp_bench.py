import io
import pathlib
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import qwen4_mtp_bench as bench


class EditChecks(unittest.TestCase):
    revised = bench.EDIT_SOURCE.replace("threshold", "cutoff")

    def test_chat_requires_answer_after_thinking(self):
        for text in (self.revised, self.revised + "</think>Done.", "</think>" + bench.EDIT_SOURCE,
                     "</think>" + self.revised[:-30]):
            self.assertFalse(bench.edit_metrics(text, None)["edit_file_present"])
        for text in ("</think>\n```python\n" + self.revised + "```",
                     "</think>" + self.revised.rstrip() + "<|im_end|>"):
            self.assertTrue(bench.edit_metrics(text, None)["edit_file_present"])

    def test_delivery_matches_final_file_across_token_boundaries(self):
        tok = SimpleNamespace(decode="".join)
        tokens = ["reason</think>\n", self.revised.rstrip().replace("\n", "\r\n"), "\n", "Done."]
        result = bench.edit_delivery(tok, tokens, None, [10, 25, 30, 55])
        self.assertEqual(result, dict(edit_file_present=True, edit_file_tokens=2,
                                      edit_file_ms=25, edit_tail_tokens=2, edit_tail_ms=30))
        tokens[2] = " changed\n"
        invalid = bench.edit_delivery(tok, tokens, None, [10, 25, 30, 55])
        self.assertFalse(invalid["edit_file_present"])
        self.assertTrue(all(v is None for k, v in invalid.items() if k != "edit_file_present"))

    def test_delivery_includes_prompt_latency_and_preserves_output(self):
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(
            "PP 1 1 8 125 0\nT 0\nT 1\nDONE 2 1 8 4 length 0 1 0\n"))
        arrivals = []
        with patch.object(bench.time, "perf_counter_ns", side_effect=[1000000, 9000000, 13000000]):
            result = bench.generate(proc, "42", 2, True, 42, arrivals=arrivals)
        self.assertEqual(result["tokens"], [0, 1])
        self.assertEqual(result["tok_s"], 250)
        prefix = self.revised[:80]
        parts = [self.revised[80:-10], self.revised[-10:] + "extra"]
        tok = SimpleNamespace(decode=lambda ids: "".join(parts[i] for i in ids))
        delivery = bench.edit_delivery(tok, result["tokens"], prefix, arrivals)
        self.assertEqual(delivery["edit_file_ms"], 12)
        self.assertEqual(delivery["edit_tail_tokens"], 0)

    def test_completion_and_prompt_length(self):
        class Tokenizer:
            def encode(self, text):
                return list(text.encode())

        with patch.object(bench, "bench_frontend", return_value=(Tokenizer(), None)):
            for prefix in (bench.EDIT_SOURCE[:80], bench.EDIT_SOURCE.partition("def summarize")[0]):
                ids = bench.edit_prompt(None, 8192, prefix=prefix)
                self.assertEqual(len(ids), 8192)
                self.assertTrue(bytes(ids).endswith(prefix.encode()))
                completion = self.revised[len(prefix):]
                self.assertTrue(bench.edit_metrics(completion, prefix)["edit_file_present"])
                changed = completion.replace("cutoff", "threshold", 1)
                self.assertFalse(bench.edit_metrics(changed, prefix)["edit_file_present"])


class WorkspaceChecks(unittest.TestCase):
    def test_only_final_answer_counts(self):
        expected = {"MAX_RETRIES": 731, "PAGE_LIMIT": 482, "FLUSH_MS": 147}
        answer = '{"MAX_RETRIES": 731, "PAGE_LIMIT": 482, "FLUSH_MS": 147}'
        self.assertTrue(bench.workspace_correct("</think>" + answer + "<|im_end|>", expected))
        for text in (answer, answer + "</think>Done", "</think>" + answer.replace("147", "963"),
                     "</think>" + answer.replace("147", "147.0")):
            self.assertFalse(bench.workspace_correct(text, expected))

    def test_edits_preserve_prefix_and_length(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return list(text.encode())

        class Template:
            def render(self, messages, **kwargs):
                return messages[-1]["content"] + "<think>"

            def opens_thinking(self, text):
                return text.endswith("<think>")

        with patch.object(bench, "bench_frontend", return_value=(Tokenizer(), Template())):
            revisions = list(bench.rust_workspace(None, 32768))
        self.assertEqual(len(revisions), 5)
        for ids, expected in revisions:
            self.assertEqual(len(ids), 32768)
            for name, value in expected.items():
                self.assertIn(f"const {name}: usize = {value};".encode(), bytes(ids))
        for (old, _), (new, _), depth in zip(revisions, revisions[1:], (90, 50, 10, 90)):
            first = bench.first_mismatch(old, new) - 1
            self.assertLessEqual(32768 * depth // 100, first)
            self.assertLess(first, 32768 * depth // 100 + 100)


if __name__ == "__main__":
    unittest.main()
