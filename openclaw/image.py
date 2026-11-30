"""Verify and optionally load the archived SG-WGRC OpenClaw image (Python 3.11+)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile


ARCHIVE_SHA = "8ef9dcd9619e2c907702d48362ddf1415b6ee6281ac73c94d50625bbf4ce5e44"
MANIFEST = "sha256:97a0f55bec1ef293c15ddd5a17cc843050387bd2369dcf2fd388b1afd40810a2"
CONFIG = "sha256:9ec79be86b47dd8836a1b7e0096a2c6d473d93792f9a0147c431615b8a362393"
TAG = "sgwgrc/openclaw:2026.9.5-frozen"


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def blob_name(digest):
    return "blobs/sha256/" + digest.removeprefix("sha256:")


def verify(path):
    checked(path.stat().st_size == 3338281472, "Archive size differs from the transfer record.")
    with path.open("rb") as raw:
        checked(hashlib.file_digest(raw, "sha256").hexdigest() == ARCHIVE_SHA,
                "Archive SHA-256 differs from the transfer record.")
    with tarfile.open(path, "r:") as archive:
        def get_json(member):
            with archive.extractfile(member) as stream:
                return json.load(stream)

        index = get_json("index.json")
        checked([x["digest"] for x in index["manifests"]] == [MANIFEST], "Unexpected OCI manifest.")
        manifest = get_json(blob_name(MANIFEST))
        checked(manifest["config"]["digest"] == CONFIG, "Unexpected OCI config.")
        config = get_json(blob_name(CONFIG))
        checked((config["os"], config["architecture"]) == ("linux", "amd64"), "Wrong platform.")
        checked(len(manifest["layers"]) == 45, "Unexpected OCI layer count.")
        for entry in [index["manifests"][0], manifest["config"], *manifest["layers"]]:
            member = archive.getmember(blob_name(entry["digest"]))
            checked(member.isfile() and member.size == entry["size"], f"Invalid blob: {member.name}")
            with archive.extractfile(member) as stream:
                actual = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
            checked(actual == entry["digest"], f"Blob digest mismatch: {member.name}")
    return {"archive_sha256": ARCHIVE_SHA, "manifest": MANIFEST, "config": CONFIG,
            "layers_verified": 45, "platform": "linux/amd64"}


def run_docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def load(path):
    subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], check=True)
    inspected = run_docker("image", "inspect", TAG, "--format", "{{.Id}}")
    if inspected.returncode == 0:
        checked(inspected.stdout.strip() in {CONFIG, MANIFEST}, f"Tag already names another image: {TAG}")
    subprocess.run(["docker", "image", "load", "--input", str(path)], check=True)
    for digest in (MANIFEST, CONFIG):
        result = run_docker("image", "inspect", digest, "--format", "{{.Id}} {{.Os}}/{{.Architecture}}")
        if result.returncode == 0 and result.stdout.strip() in {
                f"{MANIFEST} linux/amd64", f"{CONFIG} linux/amd64"}:
            subprocess.run(["docker", "image", "tag", digest, TAG], check=True)
            break
    else:
        raise ValueError("Docker loaded the archive but neither verified image ID is available.")
    probe = subprocess.check_output(["docker", "run", "--rm", "--network", "none", "--platform",
             "linux/amd64", "--entrypoint", "openclaw", TAG, "--version"], text=True).strip()
    checked("2026.9.5" in probe and "ec9c1a1" in probe, "Unexpected CLI version: " + probe)
    return {"tag": TAG, "cli": probe}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Verify without Docker (default)")
    mode.add_argument("--load", action="store_true", help="Verify, import, tag and test the CLI")
    args = parser.parse_args()
    try:
        report = verify(args.archive)
        if args.load:
            report.update(load(args.archive))
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
