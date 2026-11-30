"""Integration of the CLI with recorded admissions, independent of a running model."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import sgwgrc
from pipeline.model import save


class PipelineCLITests(unittest.TestCase):
    def test_new_validation_selects_its_own_empty_snapshot(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            source = sgwgrc.ROOT / "data"
            digest = sgwgrc.sha256((source / "sessions.jsonl").read_bytes()).hexdigest()
            save(work / "workflows.json", {"source_sha256": digest, "workflows": []})
            prior = work / "older-run" / "library"
            save(prior / "registry.json", {"version": 1, "skills": {}})
            save(work / "latest-validation.json", {"library": "older-run/library"})
            with patch("sgwgrc.Builder"), patch("pipeline.actor.native_environment", return_value={}):
                result = sgwgrc.validate_all(source, work, {}, 1)
            chosen = work / sgwgrc.read(work / "latest-validation.json")["library"]
            self.assertNotEqual(chosen, prior)
            self.assertEqual(chosen.resolve(), Path(result["library"]))
            self.assertEqual(sgwgrc.read(chosen / "registry.json")["skills"], {})
            with patch.object(sys, "argv", ["sgwgrc.py", "list-skills", "--work", str(work)]), \
                    patch("builtins.print") as output:
                sgwgrc.main()
            self.assertEqual(Path(json.loads(output.call_args.args[0])["library"]), chosen)

    def test_frozen_task_without_split_cannot_run_as_demo(self):
        with TemporaryDirectory() as temp:
            frozen = sgwgrc.rows(sgwgrc.ROOT / "data", "test.jsonl")[0]
            del frozen["split"]
            request = Path(temp) / "request.json"
            save(request, frozen)
            with patch.object(sys, "argv", ["sgwgrc.py", "run", "--examples", "--task-json", str(request)]), \
                    patch("sgwgrc.require_native") as native:
                with self.assertRaisesRegex(ValueError, "frozen"):
                    sgwgrc.main()
            native.assert_not_called()
