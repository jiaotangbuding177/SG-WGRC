"""Check portable task attachment bytes and frozen-task identity without model calls."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from pipeline.materials import assert_new_task, bind_inputs, write_material


class MaterialTests(unittest.TestCase):
    def test_identical_binary_in_two_workspaces_after_source_moves(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "source.docx"
            with ZipFile(original, "w") as archive:
                archive.writestr("word/document.xml", "<document/>")
            raw = original.read_bytes()
            reference = {"file": "source.docx", "sha256": sha256(raw).hexdigest()}
            request = {"inputs/source.docx": reference, "input.csv": "\ufeffname\r\nA\r\n"}
            bound = bind_inputs(request, root)
            original.unlink()
            for arm in ("direct", "skill"):
                workspace = root / arm
                workspace.mkdir()
                restored = bind_inputs(json.loads(json.dumps(bound)), workspace)
                write_material(workspace / "source.docx", restored["inputs/source.docx"])
                self.assertEqual((workspace / "source.docx").read_bytes(), raw)
                with ZipFile(workspace / "source.docx") as archive:
                    self.assertEqual(archive.read("word/document.xml"), b"<document/>")
                write_material(workspace / "input.csv", restored["input.csv"])
                self.assertEqual((workspace / "input.csv").read_bytes(), b"\xef\xbb\xbfname\r\nA\r\n")
                with self.assertRaises(FileExistsError):
                    write_material(workspace / "input.csv", "overwrite")

    def test_bad_digest_escape_or_mount_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            owner = root / "task"
            owner.mkdir()
            (root / "outside.txt").write_bytes(b"x")
            (owner / "inside.txt").write_bytes(b"x")
            digest = sha256(b"x").hexdigest()
            for ref in ({"file": "../outside.txt", "sha256": digest},
                        {"file": str(root / "outside.txt"), "sha256": digest},
                        {"file": "inside.txt", "sha256": "0" * 64},
                        {"base64": "not-base64!", "sha256": digest}):
                with self.subTest(ref=ref), self.assertRaises(ValueError):
                    bind_inputs({"a.bin": ref}, owner)
            for first, second in (("b.txt", "inputs/b.txt"), ("items", "items/file"),
                                  ("items/file", "items"), ("B.TXT", "b.txt")):
                with self.subTest(first=first, second=second), self.assertRaises(ValueError):
                    bind_inputs({first: "a", second: "b"}, owner)

    def test_demo_rejects_frozen_identity_and_renamed_copy(self):
        sealed = {"id": "T0082", "prompt": "Prepare   the lesson", "inputs": {"a": "A"}}
        with self.assertRaises(ValueError):
            assert_new_task(dict(sealed, id="t0082", prompt="Another request"), [sealed])
        candidate = {"id": "new", "prompt": "prepare the lesson",
                     "inputs": {"renamed": {"base64": base64.b64encode(b"A").decode("ascii"),
                                            "sha256": sha256(b"A").hexdigest()}}}
        with self.assertRaises(ValueError):
            assert_new_task(candidate, [sealed])
        assert_new_task(dict(candidate, inputs={"a": "A different syllabus"}), [sealed])
