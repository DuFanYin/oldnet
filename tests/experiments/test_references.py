"""Where a run's prompts are found (experiments.run.references).

docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments import checkouts
from experiments.llama import model_check
from experiments.run.references import prompt_tokens


class Prompts(unittest.TestCase):
    def test_prompts_of_another_checkout(self):
        """llama.cpp's reference outputs are the main checkout's when a worktree has none of its own"""
        with tempfile.TemporaryDirectory() as d:
            here, main = Path(d) / "tree", Path(d) / "main"
            name = model_check.ref_named("m-00001-of-00003.gguf", "-p1").name
            for c in (here, main):
                c.mkdir()
            with mock.patch.object(model_check, "checkouts", return_value=[here, main]):
                # to be made here; then the main one's, until this one has its own
                self.assertEqual(model_check.ref_dir("m-00001-of-00003.gguf", 1), here / "runs/ref" / name)
                for c in (main, here):
                    (c / "runs/ref" / name).mkdir(parents=True)
                    (c / "runs/ref" / name / "tokens.txt").write_text("prompt 1 2 3\n")
                    self.assertEqual(model_check.ref_dir("m-00001-of-00003.gguf", 1), c / "runs/ref" / name)
                self.assertEqual(prompt_tokens("p1", "m-00001-of-00003.gguf"), [1, 2, 3])
            with mock.patch("experiments.ROOT", here):
                self.assertEqual(checkouts(), [here])
                (here / ".git").write_text(f"gitdir: {main}/.git/worktrees/tree\n")
                self.assertEqual(checkouts(), [here, main.resolve()])


if __name__ == "__main__":
    unittest.main()
