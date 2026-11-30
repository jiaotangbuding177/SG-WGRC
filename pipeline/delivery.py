"""Open each required artifact with a reader and preserve independent inspection evidence.

Active documents are viewed only in an offline disposable reader container. The
host supplies a temporary directory containing copies of the requested outputs.
The Linux image, model profile, task directory and skill library are never writable
by the reader. Text and table files can also be opened directly on the host.
"""

import argparse
import base64
import csv
from hashlib import sha256
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from xml.etree import ElementTree as ET
import zipfile

from typing import Optional


def _hash(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def _text(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    return data.decode("utf-8-sig")


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements = []

    def handle_starttag(self, tag, attrs):
        self.elements.append(tag)


def _inspect_file(p):
    ext = p.suffix.lower()
    if ext in {
        ".csv",
        ".tsv",
        ".txt",
        ".md",
        ".json",
        ".jsonl",
        ".html",
        ".htm",
        ".ics",
        ".xml",
    }:
        s = _text(p.read_bytes())
        if not s.strip() or "\x00" in s:
            raise ValueError("Empty or malformed text")
        if ext in {".csv", ".tsv"}:
            rows = csv.reader(
                io.StringIO(s, newline=""),
                delimiter="," if ext == ".csv" else "\t",
                strict=True,
            )
            count = sum(any(v.strip() for v in row) for row in rows)
            if not count:
                raise ValueError("No nonempty table rows")
            return f"Python CSV reader opened {count} nonempty rows"
        if ext == ".json":
            json.loads(s)
        if ext == ".jsonl":
            for row in s.splitlines():
                if row.strip():
                    json.loads(row)
        if ext == ".xml":
            ET.fromstring(s)
        if ext == ".ics":
            lines = [x.upper() for x in s.splitlines() if x.strip()]
            if lines[0] != "BEGIN:VCALENDAR" or lines[-1] != "END:VCALENDAR":
                raise ValueError("Missing VCALENDAR container")
            from icalendar import Calendar

            events = Calendar.from_ical(s).walk("VEVENT")
            if not events or any(x.errors or not x.get("DTSTART") for x in events):
                raise ValueError("No usable VEVENT or invalid event fields")
            rows = [
                {
                    k: str(e.decoded(k))
                    if k in ("DTSTART", "DTEND") and e.get(k)
                    else str(e.get(k, ""))
                    for k in ("UID", "DTSTART", "DTEND", "SUMMARY")
                }
                for e in events[:100]
            ]
            return "Calendar imported with icalendar. " + json.dumps(
                {"total_events": len(events), "first_100_events": rows},
                ensure_ascii=False,
            )
        if ext in {".html", ".htm"}:
            parser = _Tags()
            parser.feed(s)
            if not parser.elements:
                raise ValueError("HTML contains no elements")
            raise ImportError(
                "A browser in the offline reader image must open this HTML"
            )
        return f"Successfully decoded and parsed {ext} file"
    office = {
        ".docx": "word/document.xml",
        ".xlsx": "xl/workbook.xml",
        ".pptx": "ppt/presentation.xml",
    }
    if ext in office:
        with zipfile.ZipFile(p) as z:
            required = {"[Content_Types].xml", "_rels/.rels", office[ext]}
            if not required.issubset(z.namelist()):
                raise ValueError("Required Office package members missing")
            if sum(x.file_size for x in z.infolist()) > 128 * 1024 * 1024:
                raise ImportError("Office package exceeds bounded test reader size")
        if ext == ".docx":
            from docx import Document

            doc = Document(p)
            return f"python-docx opened document ({len(doc.paragraphs)} paragraphs, {len(doc.tables)} tables)"
        if ext == ".xlsx":
            from openpyxl import load_workbook

            book = load_workbook(p, read_only=True)
            try:
                return f"openpyxl opened workbook ({len(book.worksheets)} worksheets)"
            finally:
                book.close()
        from pptx import Presentation

        return f"python-pptx opened presentation ({len(Presentation(p).slides)} slides)"
    if ext == ".pdf":
        from pypdf import PdfReader

        pages = len(PdfReader(p, strict=True).pages)
        if not pages:
            raise ValueError("No readable PDF pages")
        return f"pypdf opened {pages} pages"
    raise ImportError(f"No configured viewer for {ext}")


def _view(p):
    try:
        return {"status": "passed", "reason": _inspect_file(p)}
    except (ImportError, NotImplementedError) as exc:
        return {"status": "unverified", "reason": str(exc)}
    except Exception as exc:
        return {
            "status": "failed",
            "reason": f"Reader could not open this artifact: {type(exc).__name__}: {exc}",
        }


def _browser(p):
    from playwright.sync_api import sync_playwright, Error as BrowserError

    with sync_playwright() as driver:
        executable = shutil.which("chromium") or os.environ.get("CHROMIUM_PATH")
        browser = driver.chromium.launch(
            executable_path=executable or None,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(
            viewport={"width": 1280, "height": 900},
            offline=True,
            accept_downloads=False,
        )
        # The container has no networking. The request filter also records attempted external dependencies.
        external = []

        def request(route):
            url = route.request.url
            if url.startswith(("http://", "https://")):
                external.append(url.split("?", 1)[0][:160])
                route.abort()
            else:
                route.continue_()

        context.route("**/*", request)
        page = context.new_page()
        page.set_default_timeout(2000)
        page.goto(p.as_uri(), wait_until="load", timeout=10000)
        geometry = page.evaluate("""() => {
          const nodes=[...document.body.querySelectorAll('h1,h2,h3,p,td,th,label,button')];
          const visible=nodes.filter(e=>e.getBoundingClientRect().width && e.getBoundingClientRect().height);
          return {title:document.title,viewport:[innerWidth,innerHeight],
            document:[document.documentElement.scrollWidth,document.documentElement.scrollHeight],
            visibleElements:visible.length, replacementCharacters:(document.body.innerText.match(/\ufffd/g)||[]).length,
            sample:visible.slice(0,40).map(e=>({tag:e.tagName,text:e.innerText.slice(0,70)})),
            clippedText:visible.filter(e=>['hidden','clip'].includes(getComputedStyle(e).overflowX) &&
              e.scrollWidth>e.clientWidth+2).slice(0,12).map(e=>e.innerText.slice(0,80))}; }""")
        screenshot = page.screenshot(timeout=5000)
        controls = page.locator(
            "button, input[type=button], input[type=submit], [role=button]"
        )
        trials = []
        for i in range(min(controls.count(), 8)):
            try:
                page.goto(p.as_uri(), wait_until="load", timeout=5000)
                control = controls.nth(i)
                if not control.is_visible() or not control.is_enabled():
                    continue
                label = (
                    control.inner_text()
                    or control.get_attribute("value")
                    or control.get_attribute("aria-label")
                )
                before = page.locator("body").inner_text()
                control.click(timeout=1000)
                page.wait_for_timeout(150)
                after = page.locator("body").inner_text()
                delta = [x for x in after.splitlines() if x not in before.splitlines()]
                trials.append(
                    {
                        "control": str(label)[:100],
                        "changed": before != after,
                        "added_text": delta[:12],
                    }
                )
            except BrowserError:
                trials.append({"index": i, "observation": "interaction incomplete"})
        browser.close()
    return {
        "visual": {
            "reader": "Chromium (1280x900 viewport)",
            "geometry": geometry,
            "viewport_png_sha256": sha256(screenshot).hexdigest(),
            "scope": "Visible DOM text geometry and viewport raster. Unmeasured overlaps, glyph appearance or scroll views require additional inspection.",
        },
        "functional": {
            "reader": "Chromium offline",
            "clicked_controls": trials,
            "external_requests": external[:20],
            "scope": "Only recorded clicks and observed DOM changes establish behavior.",
        },
    }, [screenshot]


def _office_render(p):
    from PIL import Image, ImageStat

    tool = shutil.which("soffice") or shutil.which("libreoffice")
    if not tool or not shutil.which("pdftotext") or not shutil.which("pdftoppm"):
        raise ImportError("Document renderer unavailable")
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)

        def cmd(args):
            subprocess.run(
                args,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=25,
            )

        cmd(
            [
                tool,
                "-env:UserInstallation=" + (tmp / "profile").as_uri(),
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(tmp),
                str(p),
            ]
        )
        pdf = tmp / (p.stem + ".pdf")
        bbox = tmp / "pages.xml"
        cmd(["pdftotext", "-bbox", str(pdf), str(bbox)])
        if bbox.stat().st_size > 3_000_000:
            raise ValueError("Layout exceeds inspection bound")
        pages = ET.parse(bbox).getroot().findall(".//{*}page")
        if not 1 <= len(pages) <= 8:
            raise ValueError("Full document exceeds eight-page raster inspection bound")
        cmd(
            [
                "pdftoppm",
                "-scale-to",
                "900",
                "-gray",
                "-png",
                str(pdf),
                str(tmp / "page"),
            ]
        )
        rasters = sorted(tmp.glob("page-*.png"))
        if len(rasters) != len(pages):
            raise ValueError("Page rasterization incomplete")
        metrics = []
        images = []
        for page, raster in zip(pages, rasters):
            w, h = float(page.attrib["width"]), float(page.attrib["height"])
            words = page.findall(".//{*}word")
            outside = [
                x.text
                for x in words
                if float(x.attrib["xMin"]) < 0
                or float(x.attrib["xMax"]) > w + 1
                or float(x.attrib["yMin"]) < 0
                or float(x.attrib["yMax"]) > h + 1
            ]
            with Image.open(raster) as im:
                images.append(raster.read_bytes())
                metrics.append(
                    {
                        "page_size": [w, h],
                        "word_count": len(words),
                        "text_sample": " ".join(x.text or "" for x in words[:90]),
                        "out_of_page_words": outside[:15],
                        "raster_size": im.size,
                        "intensity_range": ImageStat.Stat(im).extrema,
                        "png_sha256": _hash(raster),
                    }
                )
    return {
        "visual": {
            "reader": "LibreOffice, Poppler raster and page word geometry",
            "pages": metrics,
            "scope": "Page rasterization, word positions and out-of-page words. Visual conflicts not established by these measurements require inspection.",
        }
    }, images


def _worker(folder, slots):
    report = {}
    for slot in slots:
        p = folder / slot
        rec = _view(p)
        rec["sha256"] = _hash(p)
        checks = {}
        images = []
        try:
            if p.suffix.lower() in {".html", ".htm"} and rec["status"] != "failed":
                checks, images = _browser(p)
                rec.update(status="passed", reason="Opened using offline Chromium")
            elif p.suffix.lower() == ".docx" and rec["status"] == "passed":
                checks, images = _office_render(p)
            elif p.suffix.lower() == ".ics" and rec["status"] == "passed":
                checks = {
                    "functional": {
                        "reader": "icalendar",
                        "import_result": rec["reason"],
                    }
                }
        except Exception as exc:
            rec["inspection_issue"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        report[slot] = {
            **rec,
            "checks": checks,
            "rasters": {
                sha256(b).hexdigest(): base64.b64encode(b).decode() for b in images
            },
        }
    return report


def _in_container(image, folder, slots):
    # The inspect run uses only an immutable image id chosen for this episode.
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image or ""):
        return {}
    here = Path(__file__).resolve()
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "192",
        "--memory",
        "1g",
        "--cpus",
        "1",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=384m",
        "--env",
        "HOME=/tmp",
        "--env",
        "TMPDIR=/tmp",
        "--env",
        "SGWGRC_READER_SLOTS=" + json.dumps(slots, ensure_ascii=True),
        "--mount",
        f"type=bind,src={folder},dst=/artifacts,readonly",
        "--mount",
        f"type=bind,src={here},dst=/inspector.py,readonly",
        "--entrypoint",
        "/bin/sh",
        image,
        "-c",
        'export PATH=/opt/eval-venv/bin:/opt/openclaw/bin:/opt/node-tools/bin:"$PATH"; exec timeout 150s python -B /inspector.py --worker /artifacts',
    ]
    try:
        result = subprocess.run(command, capture_output=True, timeout=175, check=True)
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def inspect_deliverables(
    task, workspace, *, evidence_dir=None, image: Optional[str] = None
):
    base = Path(workspace).resolve() / "outputs"
    files = {}
    observed = []
    identities = set()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        folder.chmod(0o755)
        staged = {}
        for entry in task["deliverables"]:
            name = entry["filename"] if isinstance(entry, dict) else entry
            p = base / name
            if (
                Path(name).is_absolute()
                or base.resolve() != base
                or p.resolve() != p
                or not p.resolve().is_relative_to(base)
                or not p.is_file()
                or not p.stat().st_size
            ):
                files[name] = {
                    "status": "failed",
                    "reason": "Missing, empty or irregular file",
                }
                continue
            stat = p.stat()
            identity = (stat.st_dev, stat.st_ino)
            if stat.st_ino and identity in identities:
                files[name] = {
                    "status": "failed",
                    "reason": "Another required slot uses the same underlying file",
                }
                continue
            identities.add(identity)
            if stat.st_size > 32 * 1024 * 1024:
                files[name] = {
                    "status": "unverified",
                    "reason": "File exceeds bounded inspector size",
                }
                continue
            staged_name = p.relative_to(base).as_posix()
            candidate = folder / staged_name
            candidate.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, candidate)
            candidate.chmod(0o644)
            staged[staged_name] = name
            files[name] = {**_view(candidate), "sha256": _hash(candidate)}
        complex_ext = {".html", ".htm", ".ics", ".docx", ".pptx", ".xlsx", ".pdf"}
        native = {}
        if image and any(Path(n).suffix.lower() in complex_ext for n in staged):
            # Offline HTML may load its CSS, JS, images or data from sibling outputs.
            # Keep their original names; the worker inspects only declared slots.
            allowance = 32 * 1024 * 1024
            seen = 0
            for extra in base.rglob("*"):
                if (
                    extra.resolve() != extra
                    or not extra.is_file()
                    or extra.relative_to(base).as_posix() in staged
                ):
                    continue
                size = extra.stat().st_size
                if size > allowance or seen >= 128:
                    continue
                allowance -= size
                seen += 1
                dest = folder / extra.relative_to(base)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(extra, dest)
                dest.chmod(0o644)
            native = _in_container(image, folder, list(staged))
        for staged_name, name in staged.items():
            row = files[name]
            current = native.get(staged_name, {})
            checks = {}
            if current and current.get("sha256") != row["sha256"]:
                current = {}
            if current.get("sha256") == row["sha256"]:
                row.update(
                    {k: v for k, v in current.items() if k not in ("checks", "rasters")}
                )
                checks = current.get("checks", {})
            if (
                Path(name).suffix.lower() == ".ics"
                and row["status"] == "passed"
                and not checks
            ):
                checks = {
                    "functional": {
                        "reader": "icalendar",
                        "import_result": row["reason"],
                    }
                }
            if evidence_dir:
                rasters = []
                for expected, encoded in current.get("rasters", {}).items():
                    data = base64.b64decode(encoded, validate=True)
                    digest = sha256(data).hexdigest()
                    if digest != expected:
                        raise ValueError("Independent page raster digest mismatch")
                    view = Path(evidence_dir) / f"{digest}.png"
                    view.parent.mkdir(parents=True, exist_ok=True)
                    view.write_bytes(data)
                    rasters.append({"view_file": view.name, "view_sha256": digest})
                for mode, observed_data in checks.items():
                    data = json.dumps(
                        observed_data, ensure_ascii=False, sort_keys=True
                    ).encode("utf-8")
                    digest = sha256(data).hexdigest()
                    view = Path(evidence_dir) / f"{digest}.json"
                    view.parent.mkdir(parents=True, exist_ok=True)
                    view.write_bytes(data)
                    observed.append(
                        {
                            "artifact_sha256": row["sha256"],
                            "mode": mode,
                            "tool": observed_data["reader"],
                            "inspector": "sgwgrc-independent-reader",
                            "locator": name,
                            "finding": data.decode(),
                            "view_file": view.name,
                            "view_sha256": digest,
                            "raster_views": rasters if mode == "visual" else [],
                        }
                    )
        if evidence_dir:
            f = Path(evidence_dir) / "observations.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(observed, ensure_ascii=False), encoding="utf-8")
    statuses = {r["status"] for r in files.values()}
    return {
        "files": files,
        "passed": False
        if "failed" in statuses
        else True
        if statuses == {"passed"}
        else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True, type=Path)
    print(
        json.dumps(
            _worker(
                parser.parse_args().worker,
                json.loads(os.environ["SGWGRC_READER_SLOTS"]),
            ),
            ensure_ascii=True,
        )
    )
