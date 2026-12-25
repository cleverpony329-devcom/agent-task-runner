import pytest

from agent_runner import tools as tools_module
from agent_runner.tools import ToolFailure, Workspace, make_tools


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "work"
    (root / "docs").mkdir(parents=True)
    (root / "a.txt").write_text("one\nTwo\nthree\n")
    (root / "docs" / "b.md").write_text("two again\n")
    (root / "image.bin").write_bytes(b"\xff\xfe\x00")
    (root / ".env").write_text("SECRET=two")
    (tmp_path / "outside.txt").write_text("two outside")
    (root / "link.txt").symlink_to(tmp_path / "outside.txt")
    return root


@pytest.fixture
def tools(folder):
    return {tool.name: tool for tool in make_tools(Workspace(folder), lambda path, diff: True)}


def test_list_leaves_out_hidden_and_outside_files(tools):
    assert tools["list_files"].call({}).split("\n") == ["a.txt", "image.bin", "docs/b.md"]


def test_search(tools):
    assert tools["search_files"].call({"text": "TWO"}).split("\n") == [
        "a.txt:2: Two",
        "docs/b.md:1: two again",
    ]


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "link.txt", ".env", "x/.git/y"])
def test_blocked_paths(tools, path):
    with pytest.raises(ToolFailure):
        tools["read_file"].call({"path": path})
    with pytest.raises(ToolFailure):
        tools["write_file"].call({"path": path, "content": "x"})


def test_read_in_parts(tools, monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_CHARS", 8)
    first = tools["read_file"].call({"path": "a.txt"})
    assert first == "one\nTwo\n\n[cut off; continue with start_line=3]"
    assert tools["read_file"].call({"path": "a.txt", "start_line": 3}) == "three\n"


@pytest.mark.parametrize("path", ["missing.txt", "image.bin", "docs"])
def test_unreadable_files(tools, path):
    with pytest.raises(ToolFailure):
        tools["read_file"].call({"path": path})


def test_write_shows_a_diff_and_respects_no(folder):
    seen = []

    def approve(path, diff):
        seen.append(diff)
        return path == "new/yes.txt"

    write = make_tools(Workspace(folder), approve)[-1]
    write.call({"path": "new/yes.txt", "content": "hi"})
    assert (folder / "new" / "yes.txt").read_text() == "hi"
    with pytest.raises(ToolFailure, match="declined"):
        write.call({"path": "a.txt", "content": "one\n"})
    assert (folder / "a.txt").read_text() == "one\nTwo\nthree\n"
    assert "-Two" in seen[1]
