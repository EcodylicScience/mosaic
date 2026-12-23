#!/usr/bin/env -S python3 -B
"""Run one of the PreToolUse hooks beside this file under Codex.

.codex/hooks.json runs `codex-hook-adapter.py <hook script name>`. Codex sends
a payload like Claude Code's, and the adapter bridges what differs:

- A file edit arrives as `apply_patch` with the patch text in
  `tool_input.command`. The hook gets one `Write` payload for each file the
  patch adds, updates or moves to, whose `content` is the added lines. The
  first denial ends the run.
- Codex sets no `CLAUDE_PROJECT_DIR` and does not load the `env` block of
  `.claude/settings.local.json`. That file is untracked, so only the main
  checkout has it, also for a session in a linked worktree. The adapter sets
  `CLAUDE_PROJECT_DIR` to the main checkout and adds the block's variables
  that the environment does not set.
- Codex accepts `updatedInput` only beside `permissionDecision: "allow"`, so
  the adapter adds the decision to an answer that rewrites the input.

The hook's exit code and standard error pass through, so an exit 2 still
blocks with its message.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from claude_settings import SETTINGS_LOCAL_PATH, SettingsError, environment_block
from hook_payload import read_payload
from json_value import Json, parse_json

TOOLS = Path(__file__).resolve().parent
FILE_HEADERS = ("*** Add File: ", "*** Update File: ", "*** Move to: ")


def main_checkout() -> Path:
    """Return the main checkout of the repository that holds this file, the
    checkout of this file when git cannot name it."""
    checkout = TOOLS.parent.parent.parent
    completed = subprocess.run(
        ["git", "-C", str(TOOLS), "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return checkout
    # git answers relative to the directory it runs in, or with an absolute path.
    common = (TOOLS / completed.stdout.strip()).resolve()
    return common.parent if common.name == ".git" else checkout


def hook_environment(project: Path) -> dict[str, str]:
    """Return the environment that Claude Code would give a hook of
    `project`."""
    environment = dict(os.environ)
    try:
        block = environment_block(project / SETTINGS_LOCAL_PATH)
    except SettingsError:
        block = {}
    for key, value in block.items():
        if isinstance(value, str):
            environment.setdefault(key, value)
    environment["CLAUDE_PROJECT_DIR"] = str(project)
    return environment


def patch_files(patch: str) -> dict[str, list[str]]:
    """Map each file that a patch adds, updates or moves to onto the lines it
    adds."""
    files: dict[str, list[str]] = {}
    current: str | None = None
    for line in patch.splitlines():
        header = next((h for h in FILE_HEADERS if line.startswith(h)), None)
        if header is not None:
            current = line.removeprefix(header).strip()
            files.setdefault(current, [])
        elif line.startswith("*** "):
            current = None
        elif current is not None and line.startswith("+"):
            files[current].append(line[1:])
    return files


def claude_payloads(payload: dict[str, Json]) -> list[dict[str, Json]]:
    """Return the payloads that Claude Code would send for a Codex call."""
    if payload.get("tool_name") != "apply_patch":
        return [payload]
    tool_input = payload.get("tool_input")
    patch = tool_input.get("command") if isinstance(tool_input, dict) else None
    cwd = payload.get("cwd")
    if not isinstance(patch, str) or not isinstance(cwd, str):
        return []
    return [
        {
            **payload,
            "tool_name": "Write",
            "tool_input": {
                "file_path": str(Path(cwd) / name),
                "content": "\n".join(added),
            },
        }
        for name, added in patch_files(patch).items()
    ]


def codex_answer(output: str) -> str:
    """Return a hook's output in the form Codex accepts."""
    try:
        answer = parse_json(output)
    except ValueError:
        return output
    specific = answer.get("hookSpecificOutput") if isinstance(answer, dict) else None
    if not isinstance(specific, dict) or "updatedInput" not in specific:
        return output
    specific.setdefault("permissionDecision", "allow")
    return json.dumps(answer)


def main() -> int:
    payload = read_payload()
    if payload is None:
        return 0
    command = [sys.executable, "-B", str(TOOLS / sys.argv[1])]
    environment = hook_environment(main_checkout())
    for call in claude_payloads(payload):
        completed = subprocess.run(
            command,
            input=json.dumps(call),
            stdout=subprocess.PIPE,
            text=True,
            env=environment,
            check=False,
        )
        # An answer or a failure ends the run. Codex reads one answer.
        if completed.returncode != 0 or completed.stdout.strip():
            sys.stdout.write(codex_answer(completed.stdout))
            return completed.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
