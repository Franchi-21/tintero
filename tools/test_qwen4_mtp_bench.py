import pathlib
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


if __name__ == "__main__":
    unittest.main()
