"""Tests of the mosaic PreToolUse hooks, run from this directory:

python3 -B -m unittest mosaic_hook_tests
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from json_value import Json, parse_json
from mosaic_commands import parse_step
from remote_configuration import CONFIGURATION_KEYS

TOOLS = Path(__file__).resolve().parent
REPOSITORY = TOOLS.parent.parent.parent


def answer(
    hook: str,
    command: str,
    cwd: Path = REPOSITORY,
    environment: dict[str, str] | None = None,
) -> dict[str, Json]:
    """Run `hook` on a Bash payload and return its hookSpecificOutput, empty
    when it printed nothing."""
    payload = {
        "tool_name": "Bash",
        "tool_input": {"command": command},
        "cwd": str(cwd),
        "session_id": "test",
    }
    completed = subprocess.run(
        [sys.executable, "-B", str(TOOLS / hook)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **(environment or {})},
    )
    if not completed.stdout.strip():
        return {}
    output: Json = parse_json(completed.stdout)
    assert isinstance(output, dict)
    specific = output["hookSpecificOutput"]
    assert isinstance(specific, dict)
    return specific


def denied(specific: dict[str, Json]) -> bool:
    return specific.get("permissionDecision") == "deny"


class ParseStepTest(unittest.TestCase):
    def test_a_quoted_assignment_and_a_venv_interpreter_read_as_pytest(self) -> None:
        step = parse_step(
            'PYTHONPATH="$PWD/src" .venv/bin/python -m pytest -q tests/core'
        )
        self.assertEqual(step.program, "pytest")
        self.assertEqual(step.arguments, ["-q", "tests/core"])
        self.assertEqual(step.assignments, {"PYTHONPATH": "$PWD/src"})

    def test_heavy_and_its_log_option_are_a_wrapper(self) -> None:
        step = parse_step("heavy --log /tmp/x.log .venv/bin/pytest -x")
        self.assertEqual(
            (step.wrappers, step.program, step.arguments), (["heavy"], "pytest", ["-x"])
        )

    def test_remote_with_env_wraps_the_program(self) -> None:
        step = parse_step(
            "remote env PATH=/usr/bin .venv/bin/pytest -m 'slow or not slow'"
        )
        self.assertEqual((step.wrappers, step.program), (["remote", "env"], "pytest"))


class SuiteHookTest(unittest.TestCase):
    hook = "mosaic-suite-hook.py"
    clear = {"MOSAIC_LOCAL_SUITE": ""}

    def test_full_suites_are_denied(self) -> None:
        for command in (
            'PYTHONPATH="$PWD/src" .venv/bin/python -m pytest -q -m "slow or not slow" -p no:cacheprovider',
            "heavy --log x.log .venv/bin/pytest -q",
            ".venv/bin/pytest tests/",
            "cd tests && pytest -n auto | tail -5",
            ".venv/bin/pytest -m 'not media'",
            ".venv/bin/pytest --log-cli-level INFO",
            "cd src && ../.venv/bin/pytest ../tests",
            ".claude/skills/tools/mosaic-suite",
        ):
            with self.subTest(command=command):
                self.assertTrue(
                    denied(answer(self.hook, command, environment=self.clear))
                )

    def test_narrowed_and_offloaded_runs_pass(self) -> None:
        for command in (
            "PYTHONPATH=src .venv/bin/python -m pytest -n0 tests/core/test_params.py::test_x",
            ".venv/bin/pytest tests/core/pipeline -q",
            ".venv/bin/pytest -k arena",
            ".venv/bin/pytest -m tracker",
            ".venv/bin/pytest --collect-only -q",
            "remote --log x.log .claude/skills/tools/mosaic-suite",
            "remote env PATH=/usr/bin .venv/bin/pytest -m 'slow or not slow'",
            "MOSAIC_LOCAL_SUITE=1 heavy .venv/bin/pytest -m 'slow or not slow'",
            'git commit -m "run pytest on the suite"',
            "grep -rn pytest tests/CLAUDE.md",
            ".venv/bin/pytest -kfoo",
            "cd /tmp && pytest -n auto",
            "cd tests/core && pytest -q",
        ):
            with self.subTest(command=command):
                self.assertFalse(
                    denied(answer(self.hook, command, environment=self.clear))
                )

    def test_a_run_in_another_repository_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(["git", "init", "-q", directory], check=True)
            specific = answer(
                self.hook,
                ".venv/bin/pytest",
                cwd=Path(directory),
                environment=self.clear,
            )
        self.assertFalse(denied(specific))

    def test_the_session_override_lets_a_full_suite_run(self) -> None:
        specific = answer(
            self.hook, ".venv/bin/pytest", environment={"MOSAIC_LOCAL_SUITE": "1"}
        )
        self.assertFalse(denied(specific))


class WorktreeHookTest(unittest.TestCase):
    hook = "mosaic-worktree-hook.py"

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = (
            Path(self.directory.name).resolve()
            / "repo"
            / ".claude"
            / "worktrees"
            / "branch"
        )
        (self.root / "src" / "mosaic").mkdir(parents=True)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_a_python_run_in_a_worktree_imports_its_source(self) -> None:
        (self.root / ".venv").mkdir()
        specific = answer(
            self.hook,
            ".venv/bin/python -m pytest -q tests/x.py",
            cwd=self.root / "tests",
        )
        updated = specific["updatedInput"]
        assert isinstance(updated, dict)
        command = updated["command"]
        assert isinstance(command, str)
        self.assertTrue(command.startswith(f"export PYTHONPATH={self.root / 'src'}"))
        self.assertTrue(command.endswith(".venv/bin/python -m pytest -q tests/x.py"))

    def test_a_leading_cd_into_a_worktree_counts(self) -> None:
        (self.root / ".venv").mkdir()
        specific = answer(
            self.hook, f"cd {self.root} && python3 -c 'import mosaic'", cwd=Path("/")
        )
        self.assertIn("updatedInput", specific)

    def test_a_chores_call_and_a_python_run_keep_both_prefixes(self) -> None:
        (self.root / ".venv").mkdir()
        specific = answer(
            self.hook,
            "chores done 2 && .venv/bin/python -m pytest tests/x.py",
            cwd=self.root,
        )
        updated = specific["updatedInput"]
        assert isinstance(updated, dict)
        command = str(updated["command"])
        self.assertTrue(command.startswith("export PYTHONPATH="))
        self.assertIn("export CHORES_FILE=", command)

    def test_a_chores_call_outside_a_worktree_is_still_rewritten(self) -> None:
        specific = answer(self.hook, "chores list", cwd=Path("/"))
        updated = specific["updatedInput"]
        assert isinstance(updated, dict)
        self.assertTrue(str(updated["command"]).startswith("export CHORES_FILE="))

    def test_an_absolute_environment_path_is_not_denied(self) -> None:
        specific = answer(
            self.hook,
            f"{REPOSITORY.parent}/.venv/bin/python -m pytest tests/x.py",
            cwd=self.root,
        )
        self.assertFalse(denied(specific))
        self.assertIn("updatedInput", specific)

    def test_a_missing_venv_is_denied_with_the_link_to_make(self) -> None:
        specific = answer(self.hook, ".venv/bin/pytest tests/x.py", cwd=self.root)
        self.assertTrue(denied(specific))
        self.assertIn("ln -sfn", str(specific["permissionDecisionReason"]))

    def test_other_commands_pass_untouched(self) -> None:
        (self.root / ".venv").mkdir()
        for command in (
            "git status",
            "PYTHONPATH=src python -m pytest",
            "remote .venv/bin/pytest tests/x.py",
        ):
            with self.subTest(command=command):
                self.assertEqual(answer(self.hook, command, cwd=self.root), {})

    def test_the_main_checkout_passes_untouched(self) -> None:
        self.assertEqual(
            answer(self.hook, ".venv/bin/pytest tests/x.py", cwd=REPOSITORY.parent), {}
        )


# Built at run time, so that the commit hook does not refuse this file.
ADDRESS = ".".join(["10", "4", "2", "17"])


class SpecificHostNameTest(unittest.TestCase):
    def test_only_names_prose_does_not_spell_are_searched(self) -> None:
        from importlib import util

        spec = util.spec_from_file_location(
            "commit_hook", TOOLS / "mosaic-commit-hook.py"
        )
        assert spec is not None and spec.loader is not None
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
        specific: object = getattr(module, "specific")
        assert callable(specific)
        for name, expected in (
            ("Recording", False),
            ("dorado", False),
            ("box-02", True),
            ("UniName", True),
            ("box.lan", True),
            ("*", False),
        ):
            with self.subTest(name=name):
                self.assertEqual(specific(name), expected)


class CommitHookTest(unittest.TestCase):
    hook = "mosaic-commit-hook.py"

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name).resolve()
        (self.root / "scripts").mkdir()
        (self.root / "scripts" / "gen_docs_reference.py").write_text(
            "import sys\nsys.exit(0)\n"
        )
        (self.root / "src" / "mosaic").mkdir(parents=True)
        for arguments in (
            ["init", "-q"],
            ["add", "."],
            ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
        ):
            subprocess.run(
                ["git", "-C", str(self.root), *arguments],
                check=True,
                capture_output=True,
            )

    def tearDown(self) -> None:
        self.directory.cleanup()

    def stage(self, name: str, text: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        subprocess.run(["git", "-C", str(self.root), "add", name], check=True)

    def test_a_home_path_in_an_added_line_is_denied(self) -> None:
        self.stage("docs/notes.md", f"see {Path.home()}/data\n")
        specific = answer(self.hook, 'git commit -m "notes"', cwd=self.root)
        self.assertTrue(denied(specific))
        self.assertIn("docs/notes.md", str(specific["permissionDecisionReason"]))

    def fake_home(self) -> dict[str, str]:
        """Return an environment whose home has an ssh config naming one host."""
        home = self.root / "home"
        (home / ".ssh").mkdir(parents=True, exist_ok=True)
        (home / ".ssh" / "config").write_text(f"Host box-02\n  HostName {ADDRESS}\n")
        return {"HOME": str(home)}

    def test_a_configured_host_and_pattern_are_denied(self) -> None:
        for text, environment in (
            (f"host {ADDRESS}\n", self.fake_home()),
            ("ssh box-02 ls\n", self.fake_home()),
            ("the Acme deal\n", {"MOSAIC_PRIVATE_PATTERNS": "acme"}),
        ):
            with self.subTest(text=text):
                self.stage("docs/notes.md", text)
                self.assertTrue(
                    denied(
                        answer(
                            self.hook,
                            "git commit -am wip",
                            cwd=self.root,
                            environment=environment,
                        )
                    )
                )

    def test_versions_and_example_addresses_pass(self) -> None:
        self.stage(
            "uv.lock", 'version = "13.0.3.0"\nscipy-stubs>=1.17.1.1\nhost 100.64.0.1\n'
        )
        specific = answer(
            self.hook,
            'git commit -m "Refresh the lock"',
            cwd=self.root,
            environment=self.fake_home(),
        )
        self.assertFalse(denied(specific))

    def test_a_private_commit_message_is_denied(self) -> None:
        self.stage("docs/notes.md", "plain\n")
        command = f"git commit -F - <<'EOM'\nCopied from {Path.home()}/data\nEOM"
        specific = answer(self.hook, command, cwd=self.root)
        self.assertTrue(denied(specific))
        self.assertIn("the commit message", str(specific["permissionDecisionReason"]))

    def test_an_absolute_path_outside_the_message_passes(self) -> None:
        # The repository and the message file lie under this home.
        home = {"HOME": str(self.root.parent)}
        self.stage("docs/notes.md", "plain\n")
        command = f"git -C {self.root} commit -m x"
        self.assertFalse(
            denied(answer(self.hook, command, cwd=Path("/"), environment=home))
        )
        message = self.root.parent / "message.txt"
        message.write_text("plain message\n")
        command = f"git commit -F {message}"
        self.assertFalse(
            denied(answer(self.hook, command, cwd=self.root, environment=home))
        )

    def test_a_private_message_value_or_file_is_denied(self) -> None:
        self.stage("docs/notes.md", "plain\n")
        specific = answer(
            self.hook, f'git commit -m "data on {Path.home()}/x"', cwd=self.root
        )
        self.assertTrue(denied(specific))
        message = self.root.parent / "message.txt"
        message.write_text(f"copied from {Path.home()}/x\n")
        self.assertTrue(
            denied(answer(self.hook, f"git commit -F {message}", cwd=self.root))
        )

    def test_a_failing_generator_is_a_note_and_not_a_denial(self) -> None:
        (self.root / "scripts" / "gen_docs_reference.py").write_text(
            "import sys\nsys.exit('ImportError: no pandas')\n"
        )
        self.stage("src/mosaic/feature.py", "@register_feature\nclass F:\n    pass\n")
        specific = answer(self.hook, "git commit -m feature", cwd=self.root)
        self.assertFalse(denied(specific))
        self.assertIn("could not run", str(specific.get("additionalContext")))

    def test_clean_lines_and_the_override_pass(self) -> None:
        self.stage("docs/notes.md", "version 1.2 of the guide, run at 127.0.0.1\n")
        self.assertFalse(
            denied(answer(self.hook, 'git commit -m "notes"', cwd=self.root))
        )
        self.stage("docs/notes.md", f"see {Path.home()}\n")
        self.assertFalse(
            denied(
                answer(
                    self.hook, 'MOSAIC_COMMIT_CHECKS=0 git commit -m "x"', cwd=self.root
                )
            )
        )

    def test_a_commit_outside_mosaic_passes(self) -> None:
        (self.root / "scripts" / "gen_docs_reference.py").unlink()
        self.stage("docs/notes.md", f"see {Path.home()}\n")
        self.assertEqual(answer(self.hook, 'git commit -m "x"', cwd=self.root), {})

    def test_a_stale_reference_is_denied_for_a_registering_module(self) -> None:
        (self.root / "scripts" / "gen_docs_reference.py").write_text(
            "import sys\nprint('features out of date')\nsys.exit(1)\n"
        )
        self.stage("src/mosaic/feature.py", "@register_feature\nclass F:\n    pass\n")
        specific = answer(self.hook, "git commit -m feature", cwd=self.root)
        self.assertTrue(denied(specific))
        self.assertIn(
            "docs/reference/ is stale", str(specific["permissionDecisionReason"])
        )


# A made-up task host and directory. No machine carries these names.
TASK_HOST = "task-box-7"
TASK_DIR = "/srv/task-clone-7"

# The file-editing tools of Claude Code, which Codex reports as `apply_patch`.
EDIT_TOOLS = {"Write", "Edit"}


def hook_list(configuration: Path) -> list[tuple[set[str], str, Json]]:
    """Return the PreToolUse hooks of a hooks file as (matched tools, hook
    script, timeout), in order, with `apply_patch` read as Write and Edit."""
    settings = parse_json(configuration.read_text(encoding="utf-8"))
    assert isinstance(settings, dict)
    events = settings["hooks"]
    assert isinstance(events, dict)
    groups = events["PreToolUse"]
    assert isinstance(groups, list)
    hooks: list[tuple[set[str], str, Json]] = []
    for group in groups:
        assert isinstance(group, dict)
        tools = set(str(group["matcher"]).split("|"))
        if "apply_patch" in tools:
            tools = tools - {"apply_patch"} | EDIT_TOOLS
        entries = group["hooks"]
        assert isinstance(entries, list)
        for entry in entries:
            assert isinstance(entry, dict)
            script = str(entry["command"]).split()[-1].rpartition("/")[2]
            hooks.append((tools, script, entry.get("timeout")))
    return hooks


def codex_command(script: str) -> str:
    """Return the command that .codex/hooks.json runs for a hook script."""
    settings = parse_json((REPOSITORY / ".codex" / "hooks.json").read_text())
    assert isinstance(settings, dict)
    events = settings["hooks"]
    assert isinstance(events, dict)
    groups = events["PreToolUse"]
    assert isinstance(groups, list)
    for group in groups:
        assert isinstance(group, dict)
        entries = group["hooks"]
        assert isinstance(entries, list)
        for entry in entries:
            assert isinstance(entry, dict)
            command = str(entry["command"])
            if command.endswith(f" {script}"):
                return command
    raise AssertionError(f".codex/hooks.json does not run {script}")


def git_in(directory: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@t"]
        + list(arguments),
        check=True,
        capture_output=True,
    )


class CodexHookListTest(unittest.TestCase):
    def test_codex_and_claude_list_the_same_hooks(self) -> None:
        self.assertEqual(
            hook_list(REPOSITORY / ".codex" / "hooks.json"),
            hook_list(REPOSITORY / ".claude" / "settings.json"),
        )

    def test_the_codex_hooks_file_names_no_machine_path(self) -> None:
        text = (REPOSITORY / ".codex" / "hooks.json").read_text()
        self.assertIsNone(re.search(r"/(Users|home|mnt|srv)/", text))

    def test_the_local_codex_configuration_is_ignored(self) -> None:
        lines = (REPOSITORY / ".gitignore").read_text().splitlines()
        self.assertIn(".codex/config.toml", lines)


class CodexHooksTest(unittest.TestCase):
    """Run the commands of .codex/hooks.json as Codex does, through a shell in
    the session's directory, from a linked worktree."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        base = Path(self.directory.name).resolve()
        self.main = base / "repo"
        self.home = base / "home"
        self.home.mkdir()
        shutil.copytree(
            TOOLS,
            self.main / ".claude" / "skills" / "tools",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        (self.main / "scripts").mkdir()
        (self.main / "scripts" / "gen_docs_reference.py").write_text("")
        (self.main / "src" / "mosaic").mkdir(parents=True)
        (self.main / "src" / "mosaic" / "__init__.py").write_text("")
        git_in(self.main, "init", "-q")
        git_in(self.main, "add", ".")
        git_in(self.main, "commit", "-qm", "init")
        self.worktree = self.main / ".claude" / "worktrees" / "branch"
        git_in(self.main, "worktree", "add", "-q", str(self.worktree))
        # Untracked, so only the main checkout has it.
        (self.main / ".claude" / "settings.local.json").write_text(
            json.dumps(
                {
                    "env": {
                        "REMOTE_TASK_HOST": TASK_HOST,
                        "REMOTE_TASK_DIR": TASK_DIR,
                        "MOSAIC_PRIVATE_PATTERNS": "acme",
                    }
                }
            )
        )

    def tearDown(self) -> None:
        self.directory.cleanup()

    def run_codex(
        self,
        script: str,
        command: str,
        tool: str = "Bash",
        cwd: Path | None = None,
    ) -> dict[str, Json]:
        """Run the Codex command of `script` on a `tool` call and return its
        hookSpecificOutput, empty when it printed nothing."""
        directory = cwd or self.worktree
        set_here = {
            *CONFIGURATION_KEYS,
            "CLAUDE_PROJECT_DIR",
            "MOSAIC_PRIVATE_PATTERNS",
            "MOSAIC_COMMIT_CHECKS",
            "MOSAIC_LOCAL_SUITE",
            "PYTHONPATH",
        }
        environment = {
            key: value for key, value in os.environ.items() if key not in set_here
        }
        environment["HOME"] = str(self.home)
        payload = {
            "tool_name": tool,
            "tool_input": {"command": command},
            "cwd": str(directory),
            "session_id": "test",
        }
        completed = subprocess.run(
            codex_command(script),
            shell=True,
            cwd=directory,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=True,
            env=environment,
        )
        if not completed.stdout.strip():
            return {}
        output: Json = parse_json(completed.stdout)
        assert isinstance(output, dict)
        specific = output["hookSpecificOutput"]
        assert isinstance(specific, dict)
        return specific

    def test_the_suite_hook_denies_a_full_suite(self) -> None:
        self.assertTrue(denied(self.run_codex("mosaic-suite-hook.py", "pytest")))

    def test_the_worktree_rewrite_carries_the_allow_that_codex_needs(self) -> None:
        specific = self.run_codex("mosaic-worktree-hook.py", "python3 -c pass")
        self.assertEqual(specific["permissionDecision"], "allow")
        updated = specific["updatedInput"]
        assert isinstance(updated, dict)
        self.assertIn(f"{self.worktree}/src", str(updated["command"]))

    def test_the_commit_hook_reads_the_private_patterns(self) -> None:
        (self.worktree / "notes.md").write_text("the Acme deal\n")
        git_in(self.worktree, "add", "notes.md")
        specific = self.run_codex("mosaic-commit-hook.py", "git commit -m notes")
        self.assertTrue(denied(specific))
        self.assertIn("notes.md", str(specific["permissionDecisionReason"]))

    def test_the_heavy_hook_denies_a_masked_launcher(self) -> None:
        specific = self.run_codex("heavy-hook.py", "heavy make | tail")
        self.assertTrue(denied(specific))

    def test_the_leak_hook_finds_the_names_from_a_worktree(self) -> None:
        command = f"git commit -m 'runs on {TASK_HOST}'"
        self.assertTrue(denied(self.run_codex("remote-leak-hook.py", command)))

    def test_a_patch_that_writes_a_private_name_is_denied(self) -> None:
        for header in (
            "*** Add File: docs/notes.md",
            "*** Update File: docs/notes.md\n@@",
            "*** Update File: old.md\n*** Move to: docs/notes.md\n@@",
        ):
            patch = (
                "*** Begin Patch\n*** Add File: clean.md\n+clean\n"
                f"{header}\n+ssh {TASK_HOST}\n*** End Patch"
            )
            with self.subTest(header=header):
                specific = self.run_codex(
                    "remote-leak-hook.py", patch, tool="apply_patch"
                )
                self.assertTrue(denied(specific))

    def test_clean_patches_and_the_settings_file_pass(self) -> None:
        settings = self.main / ".claude" / "settings.local.json"
        for patch in (
            "*** Add File: docs/notes.md\n+clean",
            f"*** Update File: {settings}\n@@\n+ {TASK_HOST}",
            f"*** Update File: docs/notes.md\n@@\n-ssh {TASK_HOST}\n+ssh host",
        ):
            with self.subTest(patch=patch):
                specific = self.run_codex(
                    "remote-leak-hook.py",
                    f"*** Begin Patch\n{patch}\n*** End Patch",
                    tool="apply_patch",
                )
                self.assertEqual(specific, {})

    def test_a_session_started_below_the_root_finds_the_hooks(self) -> None:
        specific = self.run_codex(
            "heavy-hook.py", "heavy make | tail", cwd=self.worktree / "src"
        )
        self.assertTrue(denied(specific))

    def test_a_checkout_without_the_adapter_is_not_blocked(self) -> None:
        (
            self.worktree / ".claude" / "skills" / "tools" / "codex-hook-adapter.py"
        ).unlink()
        self.assertEqual(self.run_codex("mosaic-suite-hook.py", "pytest"), {})


if __name__ == "__main__":
    unittest.main()
