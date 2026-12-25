"""File tools that can't leave one folder."""

from __future__ import annotations

import difflib
from collections.abc import Callable, Iterator
from pathlib import Path

from anthropic import beta_tool

MAX_CHARS = 40_000
MAX_RESULTS = 200

Approve = Callable[[str, str], bool]  # (path, diff) -> allowed


class ToolFailure(Exception):
    """A problem the model should see and can react to."""


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve(strict=True)

    def path(self, name: str) -> Path:
        """Resolve a name, following links, and refuse anything outside or hidden."""
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ToolFailure(f"{name} is outside the workspace")
        # Hidden files often hold secrets (.env) or repository internals (.git).
        if any(part.startswith(".") for part in path.relative_to(self.root).parts):
            raise ToolFailure(f"{name} is hidden and not available")
        return path

    def files(self) -> Iterator[tuple[str, Path]]:
        for folder, folders, names in self.root.walk():
            folders[:] = sorted(name for name in folders if not name.startswith("."))
            for name in sorted(names):
                relative = (folder / name).relative_to(self.root).as_posix()
                try:
                    yield relative, self.path(relative)
                except ToolFailure:
                    continue


def _read(path: Path, name: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolFailure(f"{name} is not a text file") from exc
    except OSError as exc:
        raise ToolFailure(f"cannot read {name}: {exc.strerror}") from exc


def make_tools(workspace: Workspace, approve: Approve) -> list:
    @beta_tool
    def list_files() -> str:
        """List every file in the workspace. Hidden files are left out."""
        names = [name for name, _ in workspace.files()]
        extra = len(names) - MAX_RESULTS
        more = [f"... and {extra} more files"] if extra > 0 else []
        return "\n".join(names[:MAX_RESULTS] + more) or "(no files)"

    @beta_tool
    def read_file(path: str, start_line: int = 1) -> str:
        """Read a text file. Long files are cut off, with the line to continue from.

        Args:
            path: File path relative to the workspace.
            start_line: First line to return, counting from 1.
        """
        lines = _read(workspace.path(path), path).splitlines(keepends=True)
        start = max(start_line, 1) - 1
        size, end = 0, start
        while end < len(lines) and (end == start or size + len(lines[end]) <= MAX_CHARS):
            size += len(lines[end])
            end += 1
        text = "".join(lines[start:end])[:MAX_CHARS]
        if end < len(lines):
            text += f"\n[cut off; continue with start_line={end + 1}]"
        return text or "(empty)"

    @beta_tool
    def search_files(text: str) -> str:
        """Find lines containing the exact text, ignoring case.

        Args:
            text: Text to look for. This is not a regular expression.
        """
        if not text:
            raise ToolFailure("text must not be empty")
        found = []
        for name, path in workspace.files():
            try:
                lines = _read(path, name).splitlines()
            except ToolFailure:
                continue  # binary or unreadable
            for number, line in enumerate(lines, 1):
                if text.lower() in line.lower():
                    found.append(f"{name}:{number}: {line.strip()[:200]}")
                    if len(found) == MAX_RESULTS:
                        return "\n".join([*found, "[stopped; search for something narrower]"])
        return "\n".join(found) or "(no matches)"

    @beta_tool
    def write_file(path: str, content: str) -> str:
        """Create or replace a text file. The user may decline the change.

        Args:
            path: File path relative to the workspace.
            content: The complete new content of the file.
        """
        target = workspace.path(path)
        before = _read(target, path) if target.exists() else ""
        if target.exists() and before == content:
            return "no change needed"
        diff = "\n".join(
            difflib.unified_diff(
                before.splitlines(), content.splitlines(), f"old/{path}", f"new/{path}", lineterm=""
            )
        )
        if not approve(path, diff):
            raise ToolFailure("the user declined this change; don't retry it")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise ToolFailure(f"cannot write {path}: {exc.strerror}") from exc
        return f"wrote {path}"

    return [list_files, read_file, search_files, write_file]
