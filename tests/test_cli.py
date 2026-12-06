"""Open. Exercise CLI failure handling without loading a model."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aperture.cli import main


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.out = base / "output"
        self.prompts = base / "prompts.json"
        self.prompts.write_text('["one"]', encoding="utf-8")
        header = base / "header-only.gguf"
        header.write_bytes(b"GGUF")
        self.args = ["capture", "--gguf", str(header), "--out", str(self.out),
                     "--prompts", str(self.prompts), "--layers", "early,middle,late"]

    def fails(self, message):
        errors = io.StringIO()
        with redirect_stderr(errors), redirect_stdout(io.StringIO()):
            self.assertEqual(main(self.args), 1)
        self.assertIn("Open", errors.getvalue())
        self.assertIn(message, errors.getvalue())

    def test_never_overwrite(self):
        self.out.mkdir()
        existing = self.out / "keep"
        existing.write_text("existing")
        with patch("aperture.runtime.run_native") as run:
            self.fails("new or empty")
            run.assert_not_called()
        self.assertEqual(existing.read_text(), "existing")

    def test_input_checked_before_model_load(self):
        with patch("aperture.runtime.run_native") as run:
            self.args[-1] = "early,invalid"
            self.fails("--layers")
            self.args[-1] = "all"
            self.prompts.write_text("[]")
            self.fails("at least one")
            run.assert_not_called()

    def test_preserve_tensor_diagnostic_and_discard_partial_files(self):
        def failed(gguf, prompts, stage, spec, ctx, verbose):
            stage.mkdir()
            (stage / "partial.npy").touch()
            raise ValueError("missing l_last-7 / l_out-7; observed tensor names: residual-7")

        with patch("aperture.runtime.run_native", side_effect=failed):
            self.fails("missing l_last-7 / l_out-7; observed tensor names: residual-7")
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.out.parent.glob(".aperture-*")))

    def test_refuse_incomplete_native_capture(self):
        def incomplete(gguf, prompts, stage, spec, ctx, verbose):
            stage.mkdir()
            (stage / "manifest.json").write_text(
                '{"status":"Open","embedding":3,"channels":1,"layers":3,'
                '"selected_layers":[0,1,2],"prompts":[{"prompt_id":"p01"}]}')
            return {}

        with patch("aperture.runtime.run_native", side_effect=incomplete):
            self.fails("expected 3 .npy files")
        self.assertFalse(self.out.exists())
