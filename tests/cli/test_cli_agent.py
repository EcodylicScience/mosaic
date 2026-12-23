"""``mosaic agent``: printing the agent guide and pointing a project at it."""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Final

import pytest
import yaml
from typer.core import TyperGroup, TyperOption
from typer.main import get_command
from typer.testing import CliRunner

from mosaic.agent import (
    BLOCK_BEGIN,
    BLOCK_END,
    MCP_CONFIG,
    SKILL_DIRECTORY,
    Installation,
    find_installation,
    guide_text,
    mcp_server_entry,
    server_command,
    skill_stub,
    with_mcp_server,
)
from mosaic.cli import app
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.parallelism import ParallelLimits
from mosaic.core.pipeline.graph import CleanupPolicy
from tests.helpers import TWO_CARDS, install_fake_nvidia_smi, make_dataset, run_child

runner = CliRunner()

CONSOLIDATE: Final = Path(".claude") / "skills" / "consolidate-into-mosaic" / "SKILL.md"
"""Where the consolidation skill goes, relative to the project directory."""


def served_manifest(base: Path) -> str:
    """The manifest of a dataset made in ``base / "named"``, as ``--dataset`` names it."""
    return str(make_dataset(base / "named", name="named").manifest_path.resolve())


def frontmatter(text: str) -> dict[str, object]:
    """The YAML mapping between a file's opening ``---`` lines."""
    assert text.startswith("---\n"), text[:80]
    header, separator, _body = text[len("---\n") :].partition("\n---\n")
    assert separator, "the frontmatter is never closed"
    parsed: dict[str, object] = yaml.safe_load(header)
    return parsed


def code_spans(markdown: str) -> list[str]:
    """The inline code spans of *markdown*, each joined onto one line."""
    return [" ".join(span.split()) for span in re.findall(r"`([^`]+)`", markdown)]


def unknown_cli_names(markdown: str) -> list[str]:
    """The commands and options *markdown* names that the ``mosaic`` CLI does not have.

    A span starting with ``mosaic `` is walked through the command tree, and its
    options are looked up on the command it reaches. A span that starts with an
    option must name one that a command of the other spans has.
    """
    unknown: list[str] = []
    named_options: set[str] = set()
    bare_options: list[str] = []
    for span in code_spans(markdown):
        words = shlex.split(span.partition("|")[0])
        if words and words[0].startswith("-") and len(words[0]) > 1:
            bare_options.append(words[0])
        if len(words) < 2 or words[0] != "mosaic":
            continue
        command = get_command(app)
        rest = words[1:]
        while isinstance(command, TyperGroup) and rest and rest[0][0] != "-":
            if rest[0] not in command.commands:
                unknown.append(span)
                break
            command = command.commands[rest.pop(0)]
        else:
            options = {
                name
                for parameter in command.params
                if isinstance(parameter, TyperOption)
                for name in parameter.opts
            }
            named_options |= options
            unknown += [
                f"{span}: {word}"
                for word in rest
                if word.startswith("-") and word.partition("=")[0] not in options
            ]
    unknown += [option for option in bare_options if option not in named_options]
    return unknown


@pytest.mark.parametrize(
    "markdown",
    [
        "`mosaic nothing`",
        "`mosaic notes nothing -m dataset.yaml`",
        "`mosaic features list --nothing word`",
        "`mosaic features list` and `--nothing`",
    ],
)
def test_the_cli_name_check_finds_a_name_that_is_not_there(markdown: str) -> None:
    assert unknown_cli_names(markdown)


def test_python_dash_m_mosaic_runs_the_cli() -> None:
    """The stub and the pointer fall back on this command when no script exists."""
    completed = run_child([sys.executable, "-m", "mosaic", "agent", "--help"])
    assert completed.returncode == 0, completed.stderr
    assert "install" in completed.stdout


def test_the_packaged_guide_is_a_skill() -> None:
    fields = frontmatter(guide_text())
    assert fields["name"] == "mosaic"
    assert isinstance(fields["description"], str) and fields["description"]


class TestGuide:
    def test_it_prints_the_guide_then_this_installation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["agent", "guide"])
        assert result.exit_code == 0, result.output
        assert result.output.startswith(guide_text().rstrip())
        installation = result.output[len(guide_text().rstrip()) :]
        assert "## This installation" in installation
        assert "Python interpreter:" in installation
        assert "Documentation:" in installation
        assert "not inside one" in installation

    def test_it_names_the_enclosing_dataset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = tmp_path / "study"
        assert runner.invoke(app, ["init", str(dataset)]).exit_code == 0
        inside = dataset / "media"
        inside.mkdir(exist_ok=True)
        monkeypatch.chdir(inside)
        result = runner.invoke(app, ["agent", "guide"])
        assert result.exit_code == 0, result.output
        assert f"(manifest {dataset.resolve() / 'dataset.yaml'})" in result.output

    def test_it_names_a_dataset_one_level_down(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = tmp_path / "study"
        assert runner.invoke(app, ["init", str(dataset)]).exit_code == 0
        (tmp_path / "notes").mkdir()
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["agent", "guide"])

        assert result.exit_code == 0, result.output
        installation = result.output[len(guide_text().rstrip()) :]
        assert "not inside one" in installation
        assert f"One level down: {dataset.resolve() / 'dataset.yaml'}" in installation

    def test_it_passes_over_a_directory_it_cannot_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if os.geteuid() == 0:
            pytest.skip("root reads every directory")
        dataset = tmp_path / "study"
        assert runner.invoke(app, ["init", str(dataset)]).exit_code == 0
        closed = tmp_path / "lost+found"
        closed.mkdir()
        closed.chmod(0o000)
        monkeypatch.chdir(tmp_path)
        try:
            result = runner.invoke(app, ["agent", "guide"])
        finally:
            closed.chmod(0o700)

        assert result.exit_code == 0, result.output
        installation = result.output[len(guide_text().rstrip()) :]
        assert f"One level down: {dataset.resolve() / 'dataset.yaml'}" in installation

    def test_it_leaves_out_a_manifest_another_tool_wrote(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        foreign = tmp_path / "other"
        foreign.mkdir()
        (foreign / "dataset.yaml").write_text(
            "name: x\nformat: csv\n", encoding="utf-8"
        )
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["agent", "guide"])

        assert result.exit_code == 0, result.output
        assert "One level down" not in result.output


def blocks_in(path: Path) -> int:
    return path.read_text(encoding="utf-8").count(BLOCK_BEGIN)


class TestInstall:
    def test_it_writes_a_stub_that_runs_the_guide(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert result.exit_code == 0, result.output
        stub = (tmp_path / SKILL_DIRECTORY / "SKILL.md").read_text(encoding="utf-8")
        fields = frontmatter(stub)
        assert fields["name"] == "mosaic"
        assert "imports mosaic" in str(fields["description"])
        assert "agent guide" in stub
        assert "-m mosaic agent guide" in stub
        assert "Never edit the installed mosaic package" in stub
        assert str(tmp_path / SKILL_DIRECTORY) in result.output
        assert "To remove" in result.output

    def test_the_stub_and_the_pointer_have_the_guide_read_in_parts(
        self, tmp_path: Path
    ) -> None:
        result = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert result.exit_code == 0, result.output
        for path in (tmp_path / SKILL_DIRECTORY / "SKILL.md", tmp_path / "CLAUDE.md"):
            text = path.read_text(encoding="utf-8")
            assert "agent guide | grep -n '^## '" in text, path
            assert "in parts" in text, path
            assert "follow the guide it prints" not in text, path

    def test_it_writes_the_consolidation_skill(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert result.exit_code == 0, result.output
        path = tmp_path / CONSOLIDATE
        text = path.read_text(encoding="utf-8")
        fields = frontmatter(text)
        assert fields["name"] == path.parent.name
        assert isinstance(fields["description"], str) and fields["description"]
        assert f"created: {path.resolve()}" in result.output
        assert str(path.parent.resolve()) in result.output.split("To remove", 1)[1]
        installation = find_installation(Path.cwd())
        assert shlex.join(installation.mosaic_command) in text
        assert shlex.join(installation.interpreter_command) in text

    def test_a_second_run_replaces_the_consolidation_skill(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / CONSOLIDATE
        assert runner.invoke(app, ["agent", "install", str(tmp_path)]).exit_code == 0
        written = path.read_text(encoding="utf-8")
        unchanged = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert f"unchanged: {path.resolve()}" in unchanged.output
        _ = path.write_text("stale", encoding="utf-8")
        updated = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert f"updated: {path.resolve()}" in updated.output
        assert path.read_text(encoding="utf-8") == written

    def test_the_pointer_block_names_the_consolidation_skill(
        self, tmp_path: Path
    ) -> None:
        assert runner.invoke(app, ["agent", "install", str(tmp_path)]).exit_code == 0
        text = (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
        block = text[text.index(BLOCK_BEGIN) : text.index(BLOCK_END)]
        assert f"`{CONSOLIDATE.as_posix()}`" in block

    def test_the_consolidation_skill_names_only_commands_the_cli_has(
        self, tmp_path: Path
    ) -> None:
        assert runner.invoke(app, ["agent", "install", str(tmp_path)]).exit_code == 0
        text = (tmp_path / CONSOLIDATE).read_text(encoding="utf-8")
        assert "`mosaic pipeline run " in " ".join(text.split())
        assert unknown_cli_names(text) == []

    def test_a_stub_without_a_script_names_one_command(self, tmp_path: Path) -> None:
        installation = Installation(
            executable=None,
            interpreter=Path(sys.executable),
            docs=None,
            manifest=None,
        )
        stub = skill_stub(installation)
        assert stub.count(installation.fallback_command) == 1
        assert "not found" not in stub

    def test_it_creates_claude_md_when_no_agent_file_exists(
        self, tmp_path: Path
    ) -> None:
        result = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert blocks_in(tmp_path / "CLAUDE.md") == 1
        assert not (tmp_path / "AGENTS.md").exists()

    def test_a_second_run_replaces_the_block(self, tmp_path: Path) -> None:
        claude = tmp_path / "CLAUDE.md"
        _ = claude.write_text("# Project\n\nOur own notes.\n", encoding="utf-8")
        first = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert first.exit_code == 0, first.output
        result = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert result.exit_code == 0, result.output
        text = claude.read_text(encoding="utf-8")
        assert text.startswith("# Project\n\nOur own notes.\n")
        assert text.count(BLOCK_BEGIN) == 1
        assert text.count(BLOCK_END) == 1
        assert "unchanged:" in result.output

    def test_a_stale_block_is_rewritten_in_place(self, tmp_path: Path) -> None:
        claude = tmp_path / "CLAUDE.md"
        stale = f"before\n{BLOCK_BEGIN}\nold pointer\n{BLOCK_END}\nafter\n"
        _ = claude.write_text(stale, encoding="utf-8")
        result = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert result.exit_code == 0, result.output
        text = claude.read_text(encoding="utf-8")
        assert "old pointer" not in text
        assert text.startswith(f"before\n{BLOCK_BEGIN}\n")
        assert text.endswith(f"{BLOCK_END}\nafter\n")

    def test_both_agent_files_get_the_block(self, tmp_path: Path) -> None:
        for name in ("CLAUDE.md", "AGENTS.md"):
            _ = (tmp_path / name).write_text(f"# {name}\n", encoding="utf-8")
        result = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert blocks_in(tmp_path / "CLAUDE.md") == 1
        assert blocks_in(tmp_path / "AGENTS.md") == 1

    def test_only_agents_md_is_not_joined_by_claude_md(self, tmp_path: Path) -> None:
        _ = (tmp_path / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")
        result = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert blocks_in(tmp_path / "AGENTS.md") == 1
        assert not (tmp_path / "CLAUDE.md").exists()

    def test_no_memory_leaves_the_agent_files_alone(self, tmp_path: Path) -> None:
        agents = tmp_path / "AGENTS.md"
        _ = agents.write_text("# Agents\n", encoding="utf-8")
        result = runner.invoke(app, ["agent", "install", str(tmp_path), "--no-memory"])
        assert result.exit_code == 0, result.output
        assert (tmp_path / SKILL_DIRECTORY / "SKILL.md").is_file()
        assert agents.read_text(encoding="utf-8") == "# Agents\n"
        assert not (tmp_path / "CLAUDE.md").exists()
        assert (tmp_path / CONSOLIDATE).is_file()

    def test_no_memory_names_an_earlier_block_for_removal(self, tmp_path: Path) -> None:
        assert runner.invoke(app, ["agent", "install", str(tmp_path)]).exit_code == 0
        result = runner.invoke(app, ["agent", "install", str(tmp_path), "--no-memory"])
        assert result.exit_code == 0, result.output
        removal = result.output.split("To remove", 1)[1]
        assert str(tmp_path.resolve() / "CLAUDE.md") in removal

    def test_an_unclosed_block_is_refused(self, tmp_path: Path) -> None:
        claude = tmp_path / "CLAUDE.md"
        _ = claude.write_text(f"{BLOCK_BEGIN}\nno end\n", encoding="utf-8")
        result = runner.invoke(app, ["agent", "install", str(tmp_path)])
        assert result.exit_code != 0
        assert BLOCK_END in result.output
        assert claude.read_text(encoding="utf-8") == f"{BLOCK_BEGIN}\nno end\n"

    def test_a_missing_directory_is_refused(self, tmp_path: Path) -> None:
        missing = tmp_path / "absent"
        result = runner.invoke(app, ["agent", "install", str(missing)])
        assert result.exit_code != 0
        assert "Directory not found" in result.output
        assert not missing.exists()


def mcp_servers(directory: Path) -> dict[str, dict[str, object]]:
    """The ``mcpServers`` object of *directory*'s ``.mcp.json``."""
    document: dict[str, dict[str, dict[str, object]]] = json.loads(
        (directory / MCP_CONFIG).read_text(encoding="utf-8")
    )
    return document["mcpServers"]


class TestInstallMcp:
    def test_it_registers_the_server_over_the_datasets_below(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path / "study", name="study")
        result = runner.invoke(app, ["agent", "install", str(tmp_path), "--mcp"])
        assert result.exit_code == 0, result.output
        entry = mcp_servers(tmp_path)["mosaic"]
        assert entry["type"] == "stdio"
        assert isinstance(entry["command"], str) and entry["command"]
        args = entry["args"]
        assert isinstance(args, list)
        assert args[-4:] == [
            "agent",
            "serve",
            "--dataset",
            str(dataset.manifest_path.resolve()),
        ]
        assert (
            str(tmp_path.resolve() / MCP_CONFIG) in result.output.split("To remove")[1]
        )

    def test_it_keeps_the_other_servers_and_replaces_its_own(
        self, tmp_path: Path
    ) -> None:
        other: dict[str, JsonValue] = {"command": "other-server", "args": []}
        existing: JsonValue = {
            "mcpServers": {"other": other, "mosaic": {"command": "old"}}
        }
        _ = (tmp_path / MCP_CONFIG).write_text(json.dumps(existing), encoding="utf-8")
        named = Path(served_manifest(tmp_path)).parent
        result = runner.invoke(
            app,
            ["agent", "install", str(tmp_path), "--mcp", "--dataset", str(named)],
        )
        assert result.exit_code == 0, result.output
        servers = mcp_servers(tmp_path)
        assert servers["other"] == other
        args = servers["mosaic"]["args"]
        assert isinstance(args, list)
        assert args[-4:] == ["agent", "serve", "--dataset", str(named.resolve())]

    @pytest.mark.parametrize("kind", ["missing", "directory without a manifest"])
    def test_a_dataset_that_does_not_exist_is_refused_and_nothing_is_written(
        self, tmp_path: Path, kind: str
    ) -> None:
        absent = tmp_path / "absent"
        if kind != "missing":
            absent.mkdir()
        result = runner.invoke(
            app,
            ["agent", "install", str(tmp_path), "--mcp", "--dataset", str(absent)],
        )
        assert result.exit_code == 1
        assert str(absent.resolve()) in result.stderr
        assert not (tmp_path / MCP_CONFIG).exists()
        assert not (tmp_path / SKILL_DIRECTORY).exists()
        assert not (tmp_path / "CLAUDE.md").exists()

    def test_a_dataset_that_is_missing_among_real_ones_is_refused(
        self, tmp_path: Path
    ) -> None:
        absent = tmp_path / "absent"
        result = runner.invoke(
            app,
            [
                "agent",
                "install",
                str(tmp_path),
                "--mcp",
                "--dataset",
                served_manifest(tmp_path),
                "--dataset",
                str(absent),
            ],
        )
        assert result.exit_code == 1
        assert str(absent.resolve()) in result.stderr
        assert not (tmp_path / MCP_CONFIG).exists()

    def test_a_directory_without_a_dataset_is_refused(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["agent", "install", str(tmp_path), "--mcp"])
        assert result.exit_code != 0
        assert "--dataset" in result.output
        assert not (tmp_path / MCP_CONFIG).exists()

    def test_a_dataset_without_mcp_is_refused(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app, ["agent", "install", str(tmp_path), "--dataset", str(tmp_path)]
        )
        assert result.exit_code == 1
        assert (
            "--dataset names the datasets of the MCP server; add --mcp or --desktop."
            in result.stderr
        )
        assert not (tmp_path / SKILL_DIRECTORY).exists()

    @pytest.mark.parametrize("config", ["[]", "{not json"])
    def test_a_config_it_cannot_merge_is_refused_before_anything_is_written(
        self, tmp_path: Path, config: str
    ) -> None:
        _ = (tmp_path / MCP_CONFIG).write_text(config, encoding="utf-8")
        result = runner.invoke(
            app,
            [
                "agent",
                "install",
                str(tmp_path),
                "--mcp",
                "--dataset",
                served_manifest(tmp_path),
            ],
        )
        assert result.exit_code != 0
        assert "install failed" in result.output
        assert (tmp_path / MCP_CONFIG).read_text(encoding="utf-8") == config
        assert not (tmp_path / SKILL_DIRECTORY).exists()
        assert not (tmp_path / "CLAUDE.md").exists()


DESKTOP_CONFIG_NAME = "claude_desktop_config.json"


def desktop_servers(path: Path) -> dict[str, dict[str, object]]:
    """The ``mcpServers`` object of the Desktop configuration at *path*."""
    document: dict[str, dict[str, dict[str, object]]] = json.loads(
        path.read_text(encoding="utf-8")
    )
    return document["mcpServers"]


class TestInstallDesktop:
    @pytest.fixture(autouse=True)
    def environment_without_pickle_trust(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Remove the variable that ``tests/conftest.py`` sets for the whole suite."""
        monkeypatch.delenv("MOSAIC_TRUST_PICKLED_FILES", raising=False)

    def configuration(self, tmp_path: Path) -> Path:
        directory = tmp_path / "desktop"
        directory.mkdir()
        return directory / DESKTOP_CONFIG_NAME

    @pytest.mark.parametrize(
        ("flags", "message"),
        [
            (
                ["--desktop", "--mcp"],
                "--desktop writes Claude Desktop's configuration and --mcp the "
                "project's; run them as two commands.",
            ),
            (
                ["--desktop", "--no-memory"],
                "--no-memory applies to the project files, which --desktop does "
                "not write.",
            ),
            (
                ["--desktop-config", "claude.json"],
                "--desktop-config applies to --desktop.",
            ),
            (
                ["--trust-pickled-files"],
                "--trust-pickled-files applies to --desktop. For Claude Code, "
                "export MOSAIC_TRUST_PICKLED_FILES=1 in the shell that starts it.",
            ),
        ],
        ids=["mcp", "no-memory", "config-alone", "trust-alone"],
    )
    def test_a_flag_combination_is_refused_with_exit_2(
        self, tmp_path: Path, flags: list[str], message: str
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        result = runner.invoke(app, ["agent", "install", str(project), *flags])
        assert result.exit_code == 2
        assert message in result.stderr
        assert result.stdout == ""
        assert list(project.iterdir()) == []

    def test_it_writes_the_entry_and_nothing_in_the_project(
        self, tmp_path: Path
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        dataset = make_dataset(project / "study", name="study")
        before = sorted(path.relative_to(project) for path in project.rglob("*"))
        configuration = self.configuration(tmp_path)

        result = runner.invoke(
            app,
            [
                "agent",
                "install",
                str(project),
                "--desktop",
                "--desktop-config",
                str(configuration),
            ],
        )

        assert result.exit_code == 0, result.output
        assert (
            sorted(path.relative_to(project) for path in project.rglob("*")) == before
        )
        entry = desktop_servers(configuration)["mosaic"]
        assert "type" not in entry
        args = entry["args"]
        assert isinstance(args, list)
        assert args[-4:] == [
            "agent",
            "serve",
            "--dataset",
            str(dataset.manifest_path.resolve()),
        ]
        env = entry["env"]
        assert isinstance(env, dict)
        assert "MOSAIC_TRUST_PICKLED_FILES" not in env
        assert result.stdout.startswith(f"created: {configuration}\n")
        assert f"env PATH={env['PATH']}" in result.stdout
        assert (
            "Quit Claude Desktop and start it again to load the server. To "
            f"remove it, delete the mosaic entry of {configuration}."
        ) in result.stdout

    def test_it_keeps_the_other_servers_and_a_second_run_changes_nothing(
        self, tmp_path: Path
    ) -> None:
        configuration = self.configuration(tmp_path)
        existing: JsonValue = {
            "preferences": {"theme": "dark"},
            "mcpServers": {"other": {"command": "other-server"}},
        }
        _ = configuration.write_text(json.dumps(existing), encoding="utf-8")
        argv = [
            "agent",
            "install",
            str(tmp_path),
            "--desktop",
            "--desktop-config",
            str(configuration),
            "--dataset",
            served_manifest(tmp_path),
        ]

        first = runner.invoke(app, argv)
        second = runner.invoke(app, argv)

        assert first.exit_code == second.exit_code == 0, first.output + second.output
        assert first.stdout.startswith(f"updated: {configuration}\n")
        assert second.stdout.startswith(f"unchanged: {configuration}\n")
        document: dict[str, object] = json.loads(configuration.read_text("utf-8"))
        assert document["preferences"] == {"theme": "dark"}
        assert desktop_servers(configuration)["other"] == {"command": "other-server"}

    def test_the_trust_flag_writes_the_variable_and_warns(self, tmp_path: Path) -> None:
        configuration = self.configuration(tmp_path)
        result = runner.invoke(
            app,
            [
                "agent",
                "install",
                str(tmp_path),
                "--desktop",
                "--desktop-config",
                str(configuration),
                "--dataset",
                served_manifest(tmp_path),
                "--trust-pickled-files",
            ],
        )
        assert result.exit_code == 0, result.output
        env = desktop_servers(configuration)["mosaic"]["env"]
        assert isinstance(env, dict)
        assert env["MOSAIC_TRUST_PICKLED_FILES"] == "1"
        assert "env MOSAIC_TRUST_PICKLED_FILES=1" in result.stdout
        assert "unpickling can run code in the file" in result.stderr

    def test_a_rerun_prints_the_env_key_it_drops(self, tmp_path: Path) -> None:
        configuration = self.configuration(tmp_path)
        earlier: JsonValue = {
            "mcpServers": {"mosaic": {"command": "old", "env": {"HAND_ADDED": "1"}}}
        }
        _ = configuration.write_text(json.dumps(earlier), encoding="utf-8")
        result = runner.invoke(
            app,
            [
                "agent",
                "install",
                str(tmp_path),
                "--desktop",
                "--desktop-config",
                str(configuration),
                "--dataset",
                served_manifest(tmp_path),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "HAND_ADDED" in result.stdout
        env = desktop_servers(configuration)["mosaic"]["env"]
        assert isinstance(env, dict)
        assert "HAND_ADDED" not in env

    def test_a_file_that_is_not_json_is_refused_and_left_alone(
        self, tmp_path: Path
    ) -> None:
        configuration = self.configuration(tmp_path)
        _ = configuration.write_text("{not json", encoding="utf-8")
        result = runner.invoke(
            app,
            [
                "agent",
                "install",
                str(tmp_path),
                "--desktop",
                "--desktop-config",
                str(configuration),
                "--dataset",
                served_manifest(tmp_path),
            ],
        )
        assert result.exit_code == 1
        assert str(configuration) in result.stderr
        assert "nothing was written" in result.stderr
        assert configuration.read_text(encoding="utf-8") == "{not json"

    def test_a_missing_configuration_directory_is_refused(self, tmp_path: Path) -> None:
        missing = tmp_path / "absent" / DESKTOP_CONFIG_NAME
        result = runner.invoke(
            app,
            [
                "agent",
                "install",
                str(tmp_path),
                "--desktop",
                "--desktop-config",
                str(missing),
                "--dataset",
                served_manifest(tmp_path),
            ],
        )
        assert result.exit_code == 1
        assert str(missing.parent) in result.stderr
        assert not missing.parent.exists()

    def test_a_dataset_that_does_not_exist_is_refused_and_nothing_is_written(
        self, tmp_path: Path
    ) -> None:
        absent = tmp_path / "absent"
        configuration = self.configuration(tmp_path)
        result = runner.invoke(
            app,
            [
                "agent",
                "install",
                str(tmp_path),
                "--desktop",
                "--desktop-config",
                str(configuration),
                "--dataset",
                str(absent),
            ],
        )
        assert result.exit_code == 1
        assert str(absent.resolve()) in result.stderr
        assert not configuration.exists()

    def test_a_missing_directory_is_refused_even_with_a_dataset(
        self, tmp_path: Path
    ) -> None:
        dataset = tmp_path / "study"
        dataset.mkdir()
        missing = tmp_path / "second-study"
        configuration = self.configuration(tmp_path)
        result = runner.invoke(
            app,
            [
                "agent",
                "install",
                "--desktop",
                "--desktop-config",
                str(configuration),
                "--dataset",
                str(dataset),
                str(missing),
            ],
        )
        assert result.exit_code == 1
        assert f"Directory not found: {missing.resolve()}" in result.stderr
        assert not configuration.exists()

    def test_a_directory_without_a_dataset_is_refused(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        configuration = self.configuration(tmp_path)
        result = runner.invoke(
            app,
            [
                "agent",
                "install",
                str(project),
                "--desktop",
                "--desktop-config",
                str(configuration),
            ],
        )
        assert result.exit_code == 1
        assert "--dataset" in result.stderr
        assert not configuration.exists()


class TestServerCommand:
    def installation(self, executable: Path | None) -> Installation:
        return Installation(
            executable=executable,
            interpreter=Path(sys.executable),
            docs=None,
            manifest=None,
        )

    def test_an_installation_with_an_executable_starts_it(self, tmp_path: Path) -> None:
        executable = tmp_path / "bin" / "mosaic"
        installation = self.installation(executable)
        dataset = tmp_path / "ds"
        entry = mcp_server_entry(installation, [dataset])
        assert entry == {
            "type": "stdio",
            "command": str(executable),
            "args": ["agent", "serve", "--dataset", str(dataset)],
        }
        assert server_command(installation, [dataset]) == (
            entry["command"],
            entry["args"],
        )

    def test_an_installation_without_an_executable_starts_the_interpreter(
        self, tmp_path: Path
    ) -> None:
        installation = self.installation(None)
        dataset = tmp_path / "ds"
        command, arguments = server_command(installation, [dataset])
        assert command == sys.executable
        assert arguments == [
            "-m",
            "mosaic",
            "agent",
            "serve",
            "--dataset",
            str(dataset),
        ]
        assert mcp_server_entry(installation, [dataset]) == {
            "type": "stdio",
            "command": command,
            "args": arguments,
        }

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("[]", "claude_desktop_config.json does not hold a JSON object"),
            (
                '{"mcpServers": []}',
                "mcpServers in claude_desktop_config.json is not a JSON object",
            ),
        ],
    )
    def test_a_refusal_names_the_configuration_it_was_given(
        self, text: str, message: str
    ) -> None:
        entry: dict[str, JsonValue] = {"command": "mosaic", "args": []}
        with pytest.raises(ValueError, match=message.replace(".", r"\.")):
            _ = with_mcp_server(text, entry, config_name="claude_desktop_config.json")


class TestServe:
    def test_without_a_dataset_it_refuses_to_start(self) -> None:
        result = runner.invoke(app, ["agent", "serve"])
        assert result.exit_code != 0
        assert "No dataset to serve" in result.output

    def test_with_dataset_roots_and_no_dataset_it_starts_empty_and_serves_a_new_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mosaic.agent.mcp.local import LocalBackend
        from mosaic.agent.mcp.spec import DatasetChange, DatasetList, call_tool

        started: dict[str, list[Path]] = {}

        def record(
            manifests: list[Path], *, dataset_roots: list[Path], **options: object
        ) -> None:
            started["manifests"] = manifests
            started["dataset_roots"] = dataset_roots

        monkeypatch.setattr("mosaic.agent.mcp.server.serve", record)
        roots = tmp_path / "datasets"
        roots.mkdir()
        config = tmp_path / "server.yaml"
        _ = config.write_text("dataset_roots: [datasets]\n", encoding="utf-8")

        result = runner.invoke(app, ["agent", "serve", "--config", str(config)])

        assert result.exit_code == 0, result.output
        assert started["manifests"] == []
        assert started["dataset_roots"] == [roots.resolve()]
        backend = LocalBackend([], warm=False, dataset_roots=started["dataset_roots"])
        before = call_tool(backend, "list_datasets", {})
        assert isinstance(before, DatasetList)
        assert (before.items, before.total) == ((), 0)

        created = call_tool(
            backend,
            "manage_dataset",
            {"action": "create", "path": "study", "name": "study", "confirm": True},
        )
        assert isinstance(created, DatasetChange)
        after = call_tool(backend, "list_datasets", {})
        assert isinstance(after, DatasetList)
        assert [item.uuid for item in after.items] == [created.dataset]

    def test_a_dataset_root_that_is_not_made_yet_does_not_stop_the_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started: dict[str, object] = {}

        def record(manifests: list[Path], **options: object) -> None:
            started["manifests"] = manifests

        monkeypatch.setattr("mosaic.agent.mcp.server.serve", record)
        config = tmp_path / "server.yaml"
        _ = config.write_text("dataset_roots: [later]\n", encoding="utf-8")

        result = runner.invoke(app, ["agent", "serve", "--config", str(config)])

        assert result.exit_code == 0, result.output
        assert started["manifests"] == []

    def test_dataset_roots_alone_do_not_accept_a_flag_that_needs_http(
        self, tmp_path: Path
    ) -> None:
        config = tmp_path / "server.yaml"
        _ = config.write_text("dataset_roots: [datasets]\n", encoding="utf-8")
        result = runner.invoke(
            app, ["agent", "serve", "--config", str(config), "--token-file", "t"]
        )
        assert result.exit_code != 0
        assert "applies with --http only" in result.output

    def test_the_refusal_names_the_roots_that_would_let_it_start(self) -> None:
        result = runner.invoke(app, ["agent", "serve"])
        assert result.exit_code != 0
        assert "dataset_roots" in result.output

    def test_an_invalid_config_is_refused(self, tmp_path: Path) -> None:
        config = tmp_path / "server.yaml"
        _ = config.write_text("datasets: 3\n", encoding="utf-8")
        result = runner.invoke(app, ["agent", "serve", "--config", str(config)])
        assert result.exit_code != 0
        assert "is invalid" in result.output

    @pytest.mark.parametrize(
        ("flags", "listed", "allowed"),
        [
            (["--allow-cleanup", "feature-runs"], "", True),
            ([], "allow_cleanup: [feature-runs]\n", True),
            ([], "", False),
        ],
        ids=["flag", "config", "neither"],
    )
    def test_serve_accepts_allow_cleanup_feature_runs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        flags: list[str],
        listed: str,
        allowed: bool,
    ) -> None:
        served: dict[str, object] = {}

        def record(manifests: object, **options: object) -> None:
            served.update(options)

        monkeypatch.setattr("mosaic.agent.mcp.server.serve", record)
        config = tmp_path / "server.yaml"
        _ = config.write_text(
            f"datasets: [{tmp_path}]\n{listed}cleanup:\n  keep_newest: 0\n",
            encoding="utf-8",
        )

        result = runner.invoke(app, ["agent", "serve", "--config", str(config), *flags])

        assert result.exit_code == 0, result.output
        assert served["allow_cleanup"] == (
            frozenset({"feature-runs"}) if allowed else frozenset()
        )
        assert served["cleanup_policy"] == CleanupPolicy(keep_newest=0)

    def test_serve_passes_the_parallelism_limits_of_the_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        served: dict[str, object] = {}

        def record(manifests: object, **options: object) -> None:
            served.update(options)

        monkeypatch.setattr("mosaic.agent.mcp.server.serve", record)
        config = tmp_path / "server.yaml"
        _ = config.write_text(
            f"datasets: [{tmp_path}]\nmax_workers: 4\nallow_process_mode: true\n",
            encoding="utf-8",
        )

        result = runner.invoke(app, ["agent", "serve", "--config", str(config)])

        assert result.exit_code == 0, result.output
        assert served["parallel_limits"] == ParallelLimits(
            max_workers=4, allow_process_mode=True, min_free_memory_fraction=0.10
        )

    def _recording_serve(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
        served: dict[str, object] = {}

        def record(manifests: object, **options: object) -> None:
            served.update(options)
            served["called"] = True

        monkeypatch.setattr("mosaic.agent.mcp.server.serve", record)
        return served

    def _config(self, tmp_path: Path, cards: str) -> Path:
        config = tmp_path / "server.yaml"
        _ = config.write_text(
            f"datasets: [{tmp_path}]\ngpu_cards: {cards}\n", encoding="utf-8"
        )
        return config

    def test_a_card_limit_naming_a_hidden_card_refuses_to_start(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ = install_fake_nvidia_smi(monkeypatch, tmp_path, TWO_CARDS)
        served = self._recording_serve(monkeypatch)
        config = self._config(tmp_path, '["0", "7"]')

        result = runner.invoke(app, ["agent", "serve", "--config", str(config)])

        assert result.exit_code == 1
        assert "the card limit names '7'" in result.stderr
        assert "gpu_cards" not in result.stderr
        assert "1:GPU-22222222" in result.stderr
        assert result.stdout == ""
        assert "called" not in served

    def test_a_card_limit_naming_a_visible_card_reaches_the_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ = install_fake_nvidia_smi(monkeypatch, tmp_path, TWO_CARDS)
        served = self._recording_serve(monkeypatch)
        config = self._config(tmp_path, '["1"]')

        result = runner.invoke(app, ["agent", "serve", "--config", str(config)])

        assert result.exit_code == 0, result.output
        assert served["gpu_cards"] == ["1"]
        assert "warning" not in result.stderr

    def test_a_card_limit_with_no_card_query_warns_and_serves(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        served = self._recording_serve(monkeypatch)
        config = self._config(tmp_path, '["0"]')

        result = runner.invoke(app, ["agent", "serve", "--config", str(config)])

        assert result.exit_code == 0, result.output
        assert "warning: GPU steps take no card lease" in result.stderr
        assert result.stdout == ""
        assert served["gpu_cards"] == ["0"]

    def test_without_a_card_limit_no_card_is_queried(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        served = self._recording_serve(monkeypatch)
        config = tmp_path / "server.yaml"
        _ = config.write_text(f"datasets: [{tmp_path}]\n", encoding="utf-8")

        result = runner.invoke(app, ["agent", "serve", "--config", str(config)])

        assert result.exit_code == 0, result.output
        assert served["gpu_cards"] is None
        assert result.stderr == ""

    def test_the_http_server_checks_and_receives_the_card_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ = install_fake_nvidia_smi(monkeypatch, tmp_path, TWO_CARDS)
        served: dict[str, object] = {}

        def record(manifests: object, **options: object) -> None:
            served.update(options)

        monkeypatch.setattr("mosaic.agent.mcp.server.serve_http", record)
        token = tmp_path / "token"
        _ = token.write_text("t" * 40, encoding="utf-8")
        token.chmod(0o600)
        argv = [
            "agent",
            "serve",
            "--http",
            "127.0.0.1:8765",
            "--token-file",
            str(token),
        ]

        hidden = runner.invoke(
            app, [*argv, "--config", str(self._config(tmp_path, '["9"]'))]
        )
        visible = runner.invoke(
            app, [*argv, "--config", str(self._config(tmp_path, '["0"]'))]
        )

        assert hidden.exit_code == 1
        assert "the card limit names '9'" in hidden.stderr
        assert served["gpu_cards"] == ["0"]
        assert visible.exit_code == 0, visible.output

    def test_an_unknown_cleanup_class_is_refused(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["agent", "serve", "--dataset", str(tmp_path), "--allow-cleanup", "tracks"],
        )
        assert result.exit_code != 0

    def test_without_the_sdk_it_names_the_extra(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "mcp", None)
        result = runner.invoke(app, ["agent", "serve", "--dataset", str(tmp_path)])
        assert result.exit_code != 0
        assert 'pip install "mosaic-behavior[mcp]"' in result.output


CONFIRMATION = {
    "hook_event_name": "Elicitation",
    "mcp_server_name": "mosaic",
    "message": (
        "mosaic asks you to confirm submit_pipeline: step 'pose' runs on lane "
        "gpu-infer. Proceed?\n\n"
        "[mosaic-confirm tool=submit_pipeline conditions=gpu_lane]"
    ),
    "mode": "form",
    "requested_schema": {
        "type": "object",
        "properties": {"confirm": {"type": "boolean"}},
        "required": ["confirm"],
    },
}
"""The input of a Claude Code Elicitation hook for one confirmation."""


class TestConfirmHook:
    def test_it_prints_the_answer_for_its_stdin(self) -> None:
        stdin = json.dumps(CONFIRMATION)

        accepted = runner.invoke(
            app, ["agent", "confirm-hook", "--approve", "gpu_lane"], input=stdin
        )
        declined = runner.invoke(
            app, ["agent", "confirm-hook", "--approve", "bind"], input=stdin
        )
        asked = runner.invoke(
            app,
            ["agent", "confirm-hook", "--approve", "bind", "--otherwise", "ask"],
            input=stdin,
        )

        assert accepted.exit_code == declined.exit_code == asked.exit_code == 0
        assert json.loads(accepted.stdout)["hookSpecificOutput"] == {
            "hookEventName": "Elicitation",
            "action": "accept",
            "content": {"confirm": True},
        }
        assert json.loads(declined.stdout)["hookSpecificOutput"]["action"] == "decline"
        assert asked.stdout == ""

    def test_a_sealed_scoring_needs_its_own_approval(self) -> None:
        sealed = {
            **CONFIRMATION,
            "message": (
                "mosaic asks you to confirm submit_pipeline: step 'score' scores "
                "against labels over the sealed group(s) 'held'. Proceed?\n\n"
                "[mosaic-confirm tool=submit_pipeline conditions=score_sealed]"
            ),
        }
        stdin = json.dumps(sealed)

        declined = runner.invoke(
            app, ["agent", "confirm-hook", "--approve", "gpu_lane"], input=stdin
        )
        accepted = runner.invoke(
            app, ["agent", "confirm-hook", "--approve", "score_sealed"], input=stdin
        )

        assert declined.exit_code == accepted.exit_code == 0
        assert json.loads(declined.stdout)["hookSpecificOutput"]["action"] == "decline"
        assert json.loads(accepted.stdout)["hookSpecificOutput"]["action"] == "accept"

    @pytest.mark.parametrize("stdin", ["", "not json", "[1, 2]"])
    def test_malformed_stdin_prints_nothing(self, stdin: str) -> None:
        result = runner.invoke(
            app, ["agent", "confirm-hook", "--approve", "gpu_lane"], input=stdin
        )

        assert result.exit_code == 0
        assert result.stdout == ""

    def test_an_unknown_condition_is_refused(self) -> None:
        result = runner.invoke(
            app,
            ["agent", "confirm-hook", "--approve", "everything"],
            input=json.dumps(CONFIRMATION),
        )

        assert result.exit_code != 0
        assert "Unknown confirmation condition(s): everything" in result.output
        assert "gpu_lane" in result.output

    def test_the_approve_help_names_every_condition(self) -> None:
        from mosaic.agent.mcp.spec import CONFIRMATION_CONDITIONS

        result = runner.invoke(app, ["agent", "confirm-hook", "--help"])

        assert result.exit_code == 0, result.output
        assert [
            name for name in CONFIRMATION_CONDITIONS if name not in result.output
        ] == []
