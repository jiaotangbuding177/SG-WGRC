"""Explain native readiness without dispatching a model or altering Docker."""
import os
from pathlib import Path
import subprocess


def _docker_check(arguments):
    try:
        result = subprocess.run(["docker", *arguments], capture_output=True, text=True,
                                errors="replace", timeout=12, check=False)
    except FileNotFoundError:
        return "cli_missing"
    except PermissionError:
        return "permission_denied"
    except subprocess.TimeoutExpired:
        return "timeout"
    except OSError:
        return "command_failed"
    if result.returncode == 0 and result.stdout.strip():
        return "ready"
    # Docker errors may contain private context URLs and paths; expose only
    # the reason category, never stdout/stderr or provider profile contents.
    error = result.stderr.lower()
    if any(s in error for s in ("permission denied", "access is denied", "access denied",
                                  "operation not permitted", "拒绝访问")):
        return "permission_denied"
    if any(s in error for s in ("no such image", "no such object")):
        return "image_missing"
    if any(s in error for s in ("cannot connect", "failed to connect", "connection refused",
                                  "cannot find the file specified", "no such file or directory",
                                  "is the docker daemon running", "找不到指定的文件")):
        return "daemon_unreachable"
    return "command_failed"


def diagnose(settings, inventory):
    """Return the inventory plus independent Docker, image, profile and probe statuses."""
    profile = "ready"
    if not inventory.get("actor_profile_sha256"):
        config = os.getenv("SGWGRC_MODEL_CONFIG")
        profile = "not_configured"
        if config:
            try:
                profile = "invalid_or_unreadable" if Path(config).exists() else "file_missing"
            except (OSError, ValueError):
                profile = "invalid_or_unreadable"

    docker, image = "ready", "ready"
    if not inventory.get("image_id"):
        docker = _docker_check(["version", "--format", "{{.Server.Version}}"])
        image = "not_checked"
        if docker == "ready":
            image_name = settings.get("image")
            if not image_name:
                from .actor import IMAGE
                image_name = IMAGE
            image = _docker_check(["image", "inspect", "--format", "{{.Id}}", image_name])

    runtime_files = inventory.get("runtime_files") or {}
    runtime = "ready" if runtime_files and all(runtime_files.values()) else "missing_or_unreadable"
    tools = "not_checked"
    if inventory.get("probe") == "complete":
        commands = (inventory.get("tools") or {}).get("commands", {})
        tools = "ready" if commands.get("openclaw") else "openclaw_missing"
    elif inventory.get("image_id"):
        tools = "probe_failed"
    return {**inventory, "diagnostics": {"docker": docker, "image": image, "model_profile": profile,
                                         "runtime_files": runtime, "container_tools": tools}}
