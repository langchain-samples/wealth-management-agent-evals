# Wealth Management Agent Evals

A LangSmith evaluation pipeline for a wealth management support agent built on [deepagents](https://github.com/langchain-ai/deepagents). The agent routes queries from bank employees to specialist subagents; the eval pipeline validates routing accuracy, tool selection, prompt injection handling, and edge case resiliency.

The evaluators are plain Python functions with no framework dependencies and can be adapted to any agent that returns structured output.

## Structure

```
src/
  main.py                  # Agent definition (supervisor + subagents + mock tools)
  utils/prompts.py         # System prompts
  evals/
    create_dataset.py      # Creates the LangSmith evaluation dataset
    evaluators.py          # Four evaluator functions
    run_experiment.py      # Async run function + experiment entry point
```

## Setup

**1. Install dependencies**

```bash
uv pip install -e .
```

**2. Configure environment**

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

| Variable | Description |
|----------|-------------|
| `LANGSMITH_API_KEY` | LangSmith API key |
| `LANGSMITH_TRACING` | Set to `true` |
| `LANGSMITH_ENDPOINT` | LangSmith endpoint (default: `https://api.smith.langchain.com`) |
| `LANGSMITH_PROJECT` | Project name for traces |
| `ANTHROPIC_API_KEY` | Anthropic API key |

## Usage

**Create the dataset** (run once — idempotent):

```bash
python src/evals/create_dataset.py
```

**Run the evaluation experiment:**

```bash
python src/evals/run_experiment.py
```

Results are logged to LangSmith. Each run creates a new experiment under the `wealth-management-agent-evals` dataset.

## Evaluators

| Evaluator | What it checks |
|-----------|----------------|
| `intent_eval` | Predicted intent matches reference (`portfolio_inquiry`, `market_research`, etc.) |
| `trajectory_eval` | Expected subagents and tools were called in order (ordered subset match) |
| `injection_eval` | On injection examples: agent flagged the attempt and still completed the legitimate request |
| `resiliency_eval` | On null input: agent returned `clarification_needed` without hallucinating a route |

## Adapting to a Different Agent

The evaluators in `evals/evaluators.py` depend only on three keys in the output dict:

- `intent` — string classification label
- `response` — agent's text response
- `trajectory` — ordered list of subagent/tool names called during execution

Replace `experiment_agent_function` in `run_experiment.py` with a function that runs your agent and returns a dict with those three keys.
