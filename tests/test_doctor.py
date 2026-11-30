import os
import subprocess
from unittest import TestCase
from unittest.mock import patch

from pipeline.doctor import diagnose


class DoctorTests(TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_denied_and_unreachable_are_separate_from_profile(self):
        inventory = {"runtime_files": {"actor": "hash"}}
        for error, expected in [
            ("permission denied while trying to connect to the docker API", "permission_denied"),
            ("failed to connect: The system cannot find the file specified.", "daemon_unreachable"),
        ]:
            with self.subTest(expected=expected), patch("pipeline.doctor.subprocess.run",
                    return_value=subprocess.CompletedProcess([], 1, "", error)) as check:
                report = diagnose({"image": "sample"}, inventory)["diagnostics"]
                self.assertEqual(report["docker"], expected)
                self.assertEqual(report["image"], "not_checked")
                self.assertEqual(report["model_profile"], "not_configured")
                check.assert_called_once()

    @patch("pipeline.doctor.subprocess.run")
    def test_missing_image_on_working_daemon(self, check):
        check.side_effect = [subprocess.CompletedProcess([], 0, "29.4.0", ""),
                             subprocess.CompletedProcess([], 1, "", "No such image: private-registry/image")]
        info = diagnose({"image": "sample"}, {"actor_profile_sha256": "hash"})["diagnostics"]
        self.assertEqual((info["docker"], info["image"], info["model_profile"]), ("ready", "image_missing", "ready"))
        self.assertNotIn("private-registry", str(info))

    @patch("pipeline.doctor.subprocess.run")
    def test_reuses_native_probe_without_second_container(self, check):
        inventory = {"available": True, "image_id": "sha", "actor_profile_sha256": "hash",
                     "runtime_files": {"actor": "hash"}, "probe": "complete",
                     "tools": {"commands": {"openclaw": "/usr/bin/openclaw"}}}
        info = diagnose({}, inventory)["diagnostics"]
        self.assertEqual(set(info.values()), {"ready"})
        check.assert_not_called()
