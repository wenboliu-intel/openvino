"""CPU-only negative fixtures for the DSL artifact preflight."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from check_package import PackageError, check_package, main, sha256


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "weights").mkdir()
        (self.root / "generated").mkdir()
        self.files = {
            "generated/qwen3_model.cpp": b"fixture, not executable",
            "generated/llama32_abi.hpp": b"fixture, not an ABI",
            "weights/globals.bin": b"\x00\x00",
            "weights/layer_00.bin": b"\x00\x00",
            "weights/model_id.txt": ("a" * 64 + "\n").encode(),
            "weights/manifest.txt": b"globals.bin Embedding 0 2\nlayer_00.bin Wq 0 2\n",
        }
        for name, payload in self.files.items():
            (self.root / name).write_bytes(payload)
        self.metadata = {"model_id": "a" * 64, "execution_dtype": "float16", "quantization": None,
                         "config": {"n_layers": 1}, "weight_bytes": 4,
                         "artifact_sha256": {name: sha256(self.root / name) for name in self.files}}
        self.persist()

    def persist(self):
        path = self.root / "metadata.json"
        path.write_text(json.dumps(self.metadata), encoding="utf-8")
        self.digest = sha256(path)

    def replace_artifact(self, name, data):
        (self.root / name).write_bytes(data)
        self.metadata["artifact_sha256"][name] = sha256(self.root / name)
        self.persist()

    def test_integrity_does_not_authorize_inference(self):
        result = check_package(self.root, self.digest)
        self.assertEqual(result["artifact_integrity"], "passed")
        self.assertFalse(result["ov_integration_ready"])
        self.assertIn("generated ABI compatibility", result["not_validated"])

    def test_metadata_tampering(self):
        (self.root / "metadata.json").write_text("{}", encoding="ascii")
        with self.assertRaisesRegex(PackageError, "metadata SHA-256 mismatch"):
            check_package(self.root, self.digest)

    def test_weight_tampering_keeps_model_id(self):
        (self.root / "weights/layer_00.bin").write_bytes(b"\x01\x00")
        with self.assertRaisesRegex(PackageError, "artifact SHA-256 mismatch"):
            check_package(self.root, self.digest)

    def test_missing_required_hash(self):
        del self.metadata["artifact_sha256"]["generated/llama32_abi.hpp"]
        self.persist()
        with self.assertRaisesRegex(PackageError, "missing required"):
            check_package(self.root, self.digest)

    def test_unlisted_file(self):
        (self.root / "weights/extra.bin").write_bytes(b"00")
        with self.assertRaisesRegex(PackageError, "inventory differs"):
            check_package(self.root, self.digest)

    def test_missing_file(self):
        (self.root / "weights/globals.bin").unlink()
        with self.assertRaisesRegex(PackageError, "inventory differs"):
            check_package(self.root, self.digest)

    def test_traversal(self):
        self.metadata["artifact_sha256"]["../outside"] = "b" * 64
        self.persist()
        with self.assertRaisesRegex(PackageError, "inventory differs"):
            check_package(self.root, self.digest)

    def test_bad_precision(self):
        self.metadata["execution_dtype"] = "int4"
        self.persist()
        with self.assertRaisesRegex(PackageError, "FP16"):
            check_package(self.root, self.digest)

    def test_wrong_layer_count(self):
        self.metadata["config"]["n_layers"] = 2
        self.persist()
        with self.assertRaisesRegex(PackageError, "missing required"):
            check_package(self.root, self.digest)

    def test_wrong_weight_size(self):
        self.metadata["weight_bytes"] = 8
        self.persist()
        with self.assertRaisesRegex(PackageError, "weight_bytes mismatch"):
            check_package(self.root, self.digest)

    def test_unbounded_layer_count(self):
        self.metadata["config"]["n_layers"] = 10 ** 100
        self.persist()
        with self.assertRaisesRegex(PackageError, "layer count exceeds"):
            check_package(self.root, self.digest)

    def test_wrong_model_id(self):
        self.replace_artifact("weights/model_id.txt", ("b" * 64).encode())
        with self.assertRaisesRegex(PackageError, "model_id mismatch"):
            check_package(self.root, self.digest)

    def test_invalid_manifest(self):
        fixtures = [
            (b"globals.bin Embedding 0 2\n", "cover all"),
            (b"globals.bin Embedding 0 4\nlayer_00.bin Wq 0 2\n", "range"),
            (b"globals.bin Embedding 1 1\nlayer_00.bin Wq 0 2\n", "range"),
            (b"globals.bin Embedding 0 2\nglobals.bin Other 0 2\nlayer_00.bin Wq 0 2\n", "overlapping"),
            (b"globals.bin Embedding 0 2\nglobals.bin Embedding 0 2\n", "duplicate weight tensor"),
            (b"../outside Wq 0 2\n", "invalid weight manifest entry"),
        ]
        for data, message in fixtures:
            with self.subTest(message=message):
                self.replace_artifact("weights/manifest.txt", data)
                with self.assertRaisesRegex(PackageError, message):
                    check_package(self.root, self.digest)

    def test_duplicate_json_key(self):
        path = self.root / "metadata.json"
        path.write_text('{"config": {}, "config": {}}', encoding="ascii")
        with self.assertRaisesRegex(PackageError, "duplicate JSON key"):
            check_package(self.root, sha256(path))

    def test_cli_rejects_without_traceback(self):
        with contextlib.redirect_stderr(io.StringIO()) as output:
            status = main(["--package", str(self.root), "--metadata-sha256", "invalid"])
        self.assertEqual(status, 1)
        self.assertIn("DSL package rejected", output.getvalue())


if __name__ == "__main__":
    unittest.main()