"""Import selected historical retained skills from the frozen WRD_dataset LFS release.

python -m pipeline.import_retained --release /path/to/WRD_dataset \
    --output historical-library --skill teaching-html-demo
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import re
import tarfile
from tempfile import TemporaryDirectory

from .library import scan


REPO = "https://github.com/jiaotangbuding177/WRD_dataset"
RELEASE = "3a9ac4550430c50da301fd019528d96ee8ac5512"
MANIFEST_SHA256 = "4855f869b83270031f0e974e213f9aeba2a85a296dbdbd9f15bc40fba0314d6f"
CATALOG = "catalog/retained_skills_verification.json"
PREFIX = "skills/retained29/"
BLOCK = 1 << 20


def _chunks(release):
    # Git may check out the JSON with CRLF; normalize only this text manifest.
    manifest = (release / "package_manifest.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The release manifest differs from the pinned WRD_dataset release")
    parts = json.loads(manifest)["parts"]
    for part in parts:
        path = release / part["path"]
        if path.stat().st_size != part["bytes"]:
            raise ValueError(f"Missing full LFS content for {part['path']} (check git lfs pull)")
    for part in parts:
        digest = sha256()
        with (release / part["path"]).open("rb") as stream:
            while block := stream.read(BLOCK):
                digest.update(block)
                yield block
        if digest.hexdigest() != part["sha256"]:
            raise ValueError(f"LFS part failed SHA-256 verification: {part['path']}")


class _VolumeStream:
    """A bounded-buffer reader for a tar.gz split into sequential volumes."""
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.buffer = bytearray()

    def read(self, size):
        while len(self.buffer) < size:
            block = next(self.chunks, b"")
            if not block:
                break
            self.buffer.extend(block)
        result = bytes(self.buffer[:size])
        del self.buffer[:size]
        return result


def _extract(stream, names, destination):
    catalog = None
    files = {name: {} for name in names}
    with tarfile.open(fileobj=stream, mode="r|gz", bufsize=BLOCK) as archive:
        for member in archive:
            if member.name == CATALOG:
                if catalog is not None or not member.isfile():
                    raise ValueError("Invalid retained-skills catalog member")
                catalog = archive.extractfile(member).read()
                continue
            if not member.name.startswith(PREFIX) or member.isdir():
                continue
            route, _, relative = member.name[len(PREFIX):].partition("/")
            if route not in names:
                continue
            bits = relative.split("/")
            if (not member.isfile() or not relative or any(c in relative for c in "\\:")
                    or any(s in ("", ".", "..") or s.endswith((".", " "))
                           or PureWindowsPath(s).is_reserved() for s in bits)):
                raise ValueError(f"Unsafe or nonregular package member: {member.name}")
            dst = destination / route / relative
            dst.parent.mkdir(exist_ok=True, parents=True)
            digest = sha256()
            with dst.open("xb") as out:
                source = archive.extractfile(member)
                while block := source.read(BLOCK):
                    out.write(block)
                    digest.update(block)
            files[route][relative] = digest.hexdigest()
    # The tar end marker can precede the gzip/volume end. Authenticate every byte.
    while stream.read(BLOCK):
        pass
    if not catalog:
        raise ValueError("Missing historical retention catalog")
    record = json.loads(catalog)
    expected = record["sha256"]
    if (record.get("matches_original_manifest") is not True
            or record.get("expected_files") != 154 or record.get("actual_files") != 154
            or len(expected) != 154 or len({p.split("/")[0] for p in expected}) != 29):
        raise ValueError("Invalid original 29-skill / 154-file admission inventory")
    catalog_digest = sha256(catalog).hexdigest()
    archive_record = Path(".admissions") / catalog_digest / "catalog.json"
    (destination / archive_record).parent.mkdir(parents=True, exist_ok=True)
    (destination / archive_record).write_bytes(catalog)
    entries = {}
    for name, actual in files.items():
        subset = {p[len(name)+1:]: v for p, v in expected.items() if p.startswith(name + "/")}
        if "SKILL.md" not in subset or actual != subset:
            raise ValueError(f"Missing/unverified historical retained package: {name}")
        entries[name] = {"kind": "historical", "files": actual, "source": {
            "decision": "retained", "url": f"{REPO}/blob/{RELEASE}/package_manifest.json",
            "record": f"{CATALOG}#{name}", "record_sha256": catalog_digest,
            "record_file": archive_record.as_posix()}}
    return {"version": 1, "skills": entries}


def import_retained(release, output, names):
    names = set(names)
    if not names or any(not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", s) for s in names):
        raise ValueError("Supply at least one historical route ID, e.g. teaching-html-demo")
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new destination: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "library"
        staged.mkdir()
        registry = _extract(_VolumeStream(_chunks(Path(release))), names, staged)
        (staged / "registry.json").write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
        scan(staged)
        staged.rename(output)
    return registry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, help="Upstream checkout containing all 12 LFS volumes")
    parser.add_argument("--output", required=True, help="New output library directory")
    parser.add_argument("--skill", required=True, action="append", help="Historical route ID (repeatable)")
    args = parser.parse_args()
    result = import_retained(args.release, args.output, args.skill)
    print("Imported verified historical skills:", ", ".join(sorted(result["skills"])))
