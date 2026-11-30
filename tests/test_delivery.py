"""Offline formal delivery checks; fixture reports stand in for the Docker reader."""

from base64 import b64encode
from hashlib import sha256
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from pipeline.delivery import inspect_deliverables
from pipeline.score import _assess, _attach_visual_evidence, _inspectors


class DeliveryTests(unittest.TestCase):
    def test_invalid_docx_calendar_and_missing_slot(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            outputs = base / "outputs"
            outputs.mkdir()
            with zipfile.ZipFile(outputs / "plan.docx", "w") as z:
                z.writestr("notes.txt", "unrelated text")
            (outputs / "plan.ics").write_text("Plain text", encoding="utf-8")
            (outputs / "rates.csv").write_text(
                'item,price\r\n"item,one",12\r\n', encoding="utf-8"
            )
            result = inspect_deliverables(
                {"deliverables": ["plan.docx", "plan.ics", "rates.csv", "lost.md"]},
                base,
            )
            self.assertEqual(
                [r["status"] for r in result["files"].values()],
                ["failed", "failed", "passed", "failed"],
            )
            self.assertFalse(result["passed"])
            first, second = outputs / "rates.csv", outputs / "second.csv"
            try:
                os.link(first, second)
                filesystem = nullcontext()
            except PermissionError:
                # Some Windows app containers forbid creating hard links. Supply the
                # original inode metadata for the second path at the same boundary.
                second.write_bytes(first.read_bytes())
                real_stat = Path.stat

                def stat(path, *args, **kwargs):
                    return real_stat(first if path == second else path, *args, **kwargs)

                filesystem = patch.object(Path, "stat", stat)
            with filesystem:
                self.assertFalse(
                    inspect_deliverables(
                        {"deliverables": ["rates.csv", "second.csv"]}, base
                    )["passed"]
                )

    def test_browser_report_binds_raster_and_output(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            outputs = base / "outputs"
            outputs.mkdir()
            html = b"<html><h1>Actual title</h1></html>"
            (outputs / "practice.html").write_bytes(html)
            digest = sha256(html).hexdigest()
            png = b"fixture-render"
            raster_digest = sha256(png).hexdigest()
            report = {
                "practice.html": {
                    "status": "passed",
                    "reason": "Loaded",
                    "sha256": digest,
                    "checks": {
                        "visual": {
                            "reader": "Fixture",
                            "geometry": {"actual_title": "Actual title"},
                        }
                    },
                    "rasters": {raster_digest: b64encode(png).decode()},
                }
            }
            folder = base / "inspector"
            task = {"deliverables": ["practice.html"]}
            assets = outputs / "assets"
            assets.mkdir()
            (assets / "lesson.css").write_text("body{color:black}", encoding="utf-8")

            def inspect(image, staged, slots):
                self.assertEqual(slots, ["practice.html"])
                self.assertEqual(
                    (staged / "assets" / "lesson.css").read_text(), "body{color:black}"
                )
                return report

            with patch("pipeline.delivery._in_container", side_effect=inspect):
                self.assertTrue(
                    inspect_deliverables(
                        task, base, evidence_dir=folder, image="fixture"
                    )["passed"]
                )
            rows = _inspectors(folder / "observations.json", base / "frozen")
            self.assertEqual(rows[0]["artifact_sha256"], digest)
            self.assertEqual((base / "frozen" / raster_digest).read_bytes(), png)
            (folder / rows[0]["raster_views"][0]["view_file"]).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                _inspectors(folder / "observations.json", base / "retest")
            report["practice.html"]["sha256"] = "0" * 64
            other = base / "mismatch"
            with patch("pipeline.delivery._in_container", return_value=report):
                result = inspect_deliverables(
                    task, base, evidence_dir=other, image="fixture"
                )
            self.assertIsNone(result["passed"])
            self.assertEqual(list(other.glob("*.png")), [])

    def test_linked_outputs_directory_is_not_a_delivered_artifact(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            actual = root / "elsewhere"
            actual.mkdir()
            (actual / "report.md").write_text("other run")
            outputs = workspace / "outputs"
            try:
                outputs.symlink_to(actual, target_is_directory=True)
                filesystem = nullcontext()
            except OSError:
                outputs.mkdir()
                (outputs / "report.md").write_text("other run")
                real_resolve = Path.resolve

                def resolve(path, *args, **kwargs):
                    return (
                        actual
                        if path == outputs
                        else real_resolve(path, *args, **kwargs)
                    )

                filesystem = patch.object(Path, "resolve", resolve)
            with filesystem:
                self.assertFalse(
                    inspect_deliverables({"deliverables": ["report.md"]}, workspace)[
                        "passed"
                    ]
                )

    def test_visual_judge_only_sees_attached_pixels(self):
        import struct
        import zlib

        def chunk(name, data):
            return (
                struct.pack(">I", len(data))
                + name
                + data
                + struct.pack(">I", zlib.crc32(name + data))
            )

        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0\xff"))
            + chunk(b"IEND", b"")
        )
        digest = sha256(png).hexdigest()
        item = {
            "item_id": "d5",
            "dimension": "D5",
            "deliverables": ["a.docx"],
            "evidence_modes": ["visual"],
        }
        packet = {
            "evidence": {
                "A1": {
                    "mode": "visual",
                    "file": "a.docx",
                    "text": "800px",
                    "inspector": "sgwgrc-independent-reader",
                    "raster_sha256": [digest],
                }
            }
        }

        def judgment(ref, quote):
            return {
                "score": 1,
                "reason": "inspected",
                "citations": [{"id": ref, "locator": "p1", "quote": quote}],
            }

        self.assertIsNone(
            _assess(item, judgment("A1", "800px"), packet, {"a.docx": "present"})[
                "score"
            ]
        )
        with TemporaryDirectory() as tmp:
            views = Path(tmp)
            (views / digest).write_bytes(png)
            images = _attach_visual_evidence(packet, views)
            self.assertEqual(images[0][1], png)
            ref = "A1-image1"
            self.assertEqual(
                _assess(
                    item,
                    judgment(ref, packet["evidence"][ref]["text"]),
                    packet,
                    {"a.docx": "present"},
                )["score"],
                1,
            )
