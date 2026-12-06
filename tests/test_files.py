"""Open — exercise the file format with temporary synthetic arrays only."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aperture.files import inspect_vectors, layer_spec, read_prompts, resolve, verify


class Inputs(unittest.TestCase):
    def read(self, items):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.json"
            path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8-sig")
            return read_prompts(path)

    def test_prompt_text_and_ids(self):
        items = ["  hello  ", {"prompt_id": "fr-2_x", "prompt": "où ?"}]
        self.assertEqual(self.read(items), [{"prompt_id": "p01", "prompt": "  hello  "}, items[1]])

    def test_invalid_prompts(self):
        for invalid in ({}, [], [" "], [None], [{}], [{"prompt": 3}],
                        ["one", {"prompt_id": "P01", "prompt": "two"}]):
            with self.subTest(items=invalid), self.assertRaises(ValueError):
                self.read(invalid)

    def test_unsafe_ids(self):
        for name in ("", "..", "../x", "x/y", "x\\y", "x:y", "NUL", "com1", "LpT9",
                     "x" * 101, None, 3):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "prompt_id"):
                self.read([{"prompt_id": name, "prompt": "hello"}])

    def test_layer_selection(self):
        spec = layer_spec(" late, middle, early, 20, 0 ")
        self.assertEqual(resolve(spec, 40), [0, 20, 39])
        self.assertEqual(resolve("early,middle,late", 1), [0])
        self.assertEqual(resolve("all", 3), [0, 1, 2])
        for invalid in ("", "all,1", "early,", "-1", "1.0", "bogus", "40"):
            with self.subTest(spec=invalid), self.assertRaises(ValueError):
                resolve(layer_spec(invalid), 40)


class CaptureFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = {
            "status": "Open", "layers": 3, "embedding": 3, "channels": 2,
            "layer_spec": "early,late", "selected_layers": [0, 2],
            "prompts": [{"prompt_id": "a"}, {"prompt_id": "b"}],
        }
        hashes = {}
        for name in ("a", "b"):
            (self.root / name).mkdir()
            for i in (0, 2):
                path = self.root / name / f"l_out-{i}.npy"
                np.save(path, np.arange(6, dtype="<f4") + i)
                hashes[path.relative_to(self.root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.manifest["sha256"] = hashes
        self.save_manifest()
        self.target = self.root / "a" / "l_out-0.npy"

    def save_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_valid_capture(self):
        self.assertEqual(verify(self.root), self.manifest)

    def test_missing_extra_and_replaced_file(self):
        extra = self.root / "b" / "l_out-1.npy"
        extra.write_bytes(self.target.read_bytes())
        with self.assertRaisesRegex(ValueError, "unexpected.*l_out-1"):
            verify(self.root)
        self.target.unlink()
        with self.assertRaisesRegex(ValueError, "Missing.*l_out-0"):
            verify(self.root)  # Same count, wrong prompt/layer pair.
        extra.unlink()
        with self.assertRaisesRegex(ValueError, "Missing.*l_out-0"):
            verify(self.root)

    def test_vector_format(self):
        for array, reason in (
            (np.ones((2, 3), dtype="<f4"), "shape"),
            (np.ones(3, dtype="<f4"), "shape"),
            (np.ones(6, dtype="<f8"), "float32"),
            (np.ones(6, dtype=">f4"), "float32"),
            (np.full(6, np.nan, dtype="<f4"), "non-finite"),
            (np.full(6, np.inf, dtype="<f4"), "non-finite"),
        ):
            with self.subTest(reason=reason, dtype=array.dtype, shape=array.shape):
                np.save(self.target, array)
                with self.assertRaisesRegex(ValueError, reason):
                    verify(self.root)

    def test_trailing_or_truncated_bytes(self):
        data = self.target.read_bytes()
        for malformed in (data + b"x", data[:-1]):
            self.target.write_bytes(malformed)
            with self.assertRaisesRegex(ValueError, "l_out-0"):
                verify(self.root)

    def test_replaced_values_and_missing_digest(self):
        np.save(self.target, np.ones(6, dtype="<f4"))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify(self.root)
        self.manifest["sha256"].pop("a/l_out-0.npy")
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "SHA-256 entries"):
            verify(self.root)

    def test_manifest_must_match_request(self):
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            inspect_vectors(self.root, self.manifest, prompts=[{"prompt_id": "a"}])
        for change in ({"status": "unknown"}, {"channels": True}, {"embedding": 0},
                       {"selected_layers": [0, 0]}, {"selected_layers": [0, 3]},
                       {"layer_spec": "middle"}, {"prompts": [{"prompt_id": "../escape"}]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                inspect_vectors(self.root, self.manifest | change, spec=change.get("layer_spec", "early,late"))
