"""Bind task attachments to portable bytes before either execution arm starts."""
import base64
import binascii
from hashlib import sha256
import ntpath
from pathlib import Path, PureWindowsPath
import re
import unicodedata


def _relative(name):
    if not isinstance(name, str) or not name or any(c in '<>:"\\|?*' or ord(c) < 32 for c in name):
        raise ValueError(f"Expected a portable relative filename: {name!r}")
    parts = name.split("/")
    def reserved(part):
        return ntpath.isreserved(part) if hasattr(ntpath, "isreserved") else PureWindowsPath(part).is_reserved()

    if any(p in ("", ".", "..") or p.endswith((" ", ".")) or reserved(p)
           for p in parts):
        raise ValueError(f"Invalid relative filename: {name!r}")
    return parts


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Fa-f0-9]{64}", value):
        raise ValueError("An attachment requires a 64-character SHA-256 digest")
    return value.lower()


def _verify(data, expected):
    if sha256(data).hexdigest() != _digest(expected):
        raise ValueError("Attachment SHA-256 differs from its declared content")
    return data


def material_bytes(value):
    """Decode an already-bound value. A plain string is always literal UTF-8."""
    if isinstance(value, str):
        return value.encode("utf-8")
    if not isinstance(value, dict) or set(value) != {"base64", "sha256"} or not isinstance(value["base64"], str):
        raise ValueError("Expected UTF-8 text or a bound {base64, sha256} attachment")
    try:
        data = base64.b64decode(value["base64"], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 attachment content") from exc
    return _verify(data, value["sha256"])


def is_bound_material(value):
    try:
        material_bytes(value)
    except (ValueError, TypeError):
        return False
    return True


def write_material(path, value):
    """Write one verified attachment without overwriting another input."""
    data = material_bytes(value)
    with Path(path).open("xb") as stream:
        stream.write(data)


def bind_inputs(inputs, root):
    """Resolve {file, sha256} relative to the dataset or request JSON directory.

    Binary attachments become self-contained {base64, sha256} snapshots. Both
    arms and subsequent reruns can use the exact bytes after the source moves.
    """
    if not isinstance(inputs, dict):
        raise ValueError("Expected a filename-to-material mapping")
    root = Path(root).resolve()
    output, files, dirs = {}, set(), set()
    for name, value in inputs.items():
        parts = _relative(name)
        # The native adapter prepends inputs/ to unprefixed names.
        if parts[0] == "inputs":
            parts = parts[1:]
        key = tuple(unicodedata.normalize("NFC", p).casefold() for p in parts)
        parents = {key[:i] for i in range(1, len(key))}
        if not key or key in files or key in dirs or files.intersection(parents):
            raise ValueError(f"Conflicting attachment path: {name}")
        files.add(key)
        dirs.update(parents)
        if isinstance(value, str):
            material_bytes(value)
            output[name] = value
            continue
        if isinstance(value, dict) and set(value) == {"file", "sha256"}:
            path = root.joinpath(*_relative(value["file"])).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("Attachment must be a regular file within the task source directory")
            data = _verify(path.read_bytes(), value["sha256"])
        else:
            data = material_bytes(value)
        output[name] = {"base64": base64.b64encode(data).decode("ascii"), "sha256": _digest(value["sha256"])}
    return output


def assert_new_task(task, reserved_tasks):
    """Protect frozen cases when a new request has been relabelled or copied."""
    def normalized(value):
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split()) if isinstance(value, str) else ""

    def input_hashes(record):
        return sorted(sha256(material_bytes(v)).hexdigest() for v in record["inputs"].values())

    task_id, prompt = normalized(task.get("id")), normalized(task.get("prompt"))
    if not task_id or not prompt or not isinstance(task.get("inputs"), dict):
        raise ValueError("A new task requires an ID, prompt and bound inputs")
    input_digests = None
    for frozen in reserved_tasks:
        if task_id == normalized(frozen["id"]):
            raise ValueError(f"Task ID is reserved by a frozen case: {frozen['id']}")
        if prompt == normalized(frozen["prompt"]):
            if input_digests is None:
                input_digests = input_hashes(task)
            if input_digests == input_hashes(frozen):
                raise ValueError(f"New task duplicates the request and inputs of frozen case {frozen['id']}")
