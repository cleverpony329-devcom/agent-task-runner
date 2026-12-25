import json

import anthropic
import httpx2
import pytest

from agent_runner import cli
from agent_runner.agent import run_agent
from agent_runner.tools import Workspace, make_tools


def use(name, **arguments):
    return {"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": arguments}


def text(value):
    return {"type": "text", "text": value}


class FakeClaude:
    """Plays back replies through the real SDK and records what was sent."""

    def __init__(self, *replies, output_tokens=100):
        self.replies, self.output_tokens, self.requests = list(replies), output_tokens, []

    def client(self):
        return anthropic.Anthropic(
            api_key="test",
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(self)),
        )

    def __call__(self, request):
        self.requests.append(json.loads(request.content))
        stop_reason, content = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        usage = {
            "input_tokens": 1000,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": self.output_tokens,
        }
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": usage,
        }
        return httpx2.Response(200, json=body)


@pytest.fixture
def run(tmp_path):
    def start(fake, **options):
        events = []
        tools = make_tools(Workspace(tmp_path), lambda path, diff: True)
        result = run_agent(
            fake.client(), "Do it", tools, lambda name, data: events.append((name, data)), **options
        )
        return result, events

    return start


def test_runs_tools_and_reports_failures_to_the_model(run, tmp_path):
    fake = FakeClaude(
        ("tool_use", [use("write_file", path="a.txt", content="hi"), use("read_file", path="no")]),
        ("tool_use", [use("read_file", wrong="input"), use("made_up")]),
        ("end_turn", [text("Done")]),
    )
    result, events = run(fake)
    assert (tmp_path / "a.txt").read_text() == "hi"
    assert (result.status, result.text, result.steps) == ("completed", "Done", 3)
    assert result.cost_usd == pytest.approx(3 * (1000 * 4 + 100 * 20) / 1e6)
    first = fake.requests[1]["messages"][-1]["content"]
    assert [item["is_error"] for item in first] == [False, True]
    assert [item["is_error"] for item in fake.requests[2]["messages"][-1]["content"]] == [True] * 2
    assert [name for name, _ in events].count("tool") == 4
    assert events[-1][1]["status"] == "completed"


def test_step_limit(run):
    fake = FakeClaude(("tool_use", [use("list_files")]))
    result, _ = run(fake, max_steps=3)
    assert (result.status, len(fake.requests)) == ("step_limit", 3)


def test_cost_limit_is_never_passed(run):
    fake = FakeClaude(("tool_use", [use("list_files")]), output_tokens=1000)
    result, _ = run(fake, max_cost_usd=0.10)
    assert result.status == "cost_limit"
    assert 0 < result.cost_usd <= 0.10
    assert fake.requests[-1]["max_tokens"] < fake.requests[0]["max_tokens"]


@pytest.mark.parametrize("reason", ["max_tokens", "refusal"])
def test_tools_from_an_incomplete_reply_do_not_run(run, tmp_path, reason):
    result, _ = run(FakeClaude((reason, [use("write_file", path="a.txt", content="half")])))
    assert result.status == "stopped"
    assert not (tmp_path / "a.txt").exists()


def test_cli_asks_before_writing_and_saves_a_trace(tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    work.mkdir()
    fake = FakeClaude(
        ("tool_use", [use("write_file", path="a.txt", content="\x1b[2Jhi")]),
        ("end_turn", [text("Finished")]),
    )
    client = fake.client()
    monkeypatch.setattr(cli.anthropic, "Anthropic", lambda: client)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    traces = tmp_path / "traces"
    assert cli.main([str(work), "Task", "--traces", str(traces)]) == 0
    assert not (work / "a.txt").exists()
    out = capsys.readouterr().out
    assert "Finished" in out and "\x1b" not in out
    [trace] = traces.iterdir()
    events = [json.loads(line)["event"] for line in trace.read_text().splitlines()]
    assert events == ["start", "model", "tool", "model", "finish"]
