# agent-task-runner

A command-line agent that works on the files in one folder. It is small enough to read in one sitting, and focuses on what makes an agent safe to run: **approvals, spending limits and traces**.

```bash
agent-run ./my-notes "Fix the broken links in the Markdown files"
```

Before each file is written, you see a diff and choose yes or no.

## Setup

Requires Python 3.12 or later.

```bash
git clone https://github.com/cleverpony329-devcom/agent-task-runner.git
cd agent-task-runner
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Each run is billed to your Claude API account. Use version control or a copy of your files, because approved writes replace the whole file.

| Option | Default | Meaning |
|---|---|---|
| `--max-cost` | 1.00 | Stop before spending more than this, in US dollars |
| `--max-steps` | 30 | Most model calls in one run |
| `--yes` | off | Write files without asking |
| `--model` | `claude-opus-5-6` | Or `claude-sonnet-5-6` |

The exit status is 0 when the task completes, 1 when it stops early, and 2 for errors.

## How it works

1. The model gets the task and four tools: list, read, search and write files.
2. The runner carries out the tool calls and sends back the results. Failures go back too, so the model can try something else.
3. This repeats until the model finishes or reaches a limit.

**Limits.** Before every call, the runner works out what is left of the budget, sets aside the cost of resending the conversation, and caps the reply to what remains. It stops when there isn't enough for a useful reply.

**File access.** Paths are resolved, including links, and must stay inside the folder. Hidden files such as `.env` and `.git` are never listed, read or written.

**Traces.** Each run writes a JSON Lines file to `traces/` with every model call, tool call, cost and duration. Traces include the task and tool inputs, so they can contain your file contents.

**Why a hand-written loop?** The Anthropic SDK has a tool runner that is the better choice for most apps. This project writes the loop out so that it can check the budget before each call and record every step.

## Limitations

- There is no tool for running commands, so the agent can't run tests on the code it writes.
- Everything the agent reads is sent to the Claude API.
- Files may contain text that tries to mislead the model. The system prompt warns about it, but reading the diffs is your real protection, so take care with `--yes`.
- Prices are written in `agent.py` and must be updated if they change.
- Tested against a simulated API. Success rates on real tasks haven't been measured yet.

## Development

```bash
ruff check .
pytest   # no key or network needed
```

## License

MIT
