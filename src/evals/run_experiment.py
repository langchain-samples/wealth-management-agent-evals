"""Run evaluation experiment against the LangSmith dataset."""

import asyncio
import uuid
from dotenv import load_dotenv
from langsmith import Client

from evals.evaluators import evaluators
from main import agent

load_dotenv()

DATASET_NAME = "wealth-management-agent-evals"
ls_client = Client()

DEEPAGENTS_INTERNAL_TOOLS = {"write_todos", "read_todos", "glob", "ls", "grep", "read_file", "write_file"}


async def experiment_agent_function(inputs: dict) -> dict:
    if not inputs.get("query"):
        return {"intent": "clarification_needed", "response": "", "trajectory": []}

    trajectory = []
    final_response = None

    async for chunk in agent.astream(
        {"messages": [inputs["query"] or ""]},
        {"configurable": {"thread_id": str(uuid.uuid4())}},
        subgraphs=True,
        stream_mode="updates",
    ):
        # deepagents emits (namespace, data) tuples when subgraphs=True
        ns, data = chunk if isinstance(chunk, tuple) else (chunk.get("ns", ()), chunk.get("data", {}))
        is_subagent = any(str(s).startswith("tools:") for s in ns)

        if isinstance(data, dict):
            for node_data in data.values():
                if isinstance(node_data, dict):
                    if "structured_response" in node_data:
                        final_response = node_data["structured_response"]
                    for msg in node_data.get("messages", []):
                        for tc in getattr(msg, "tool_calls", []):
                            if not is_subagent and tc["name"] == "task":
                                trajectory.append(tc["args"]["subagent_type"])
                            elif is_subagent and tc["name"] != "task" and tc["name"] not in DEEPAGENTS_INTERNAL_TOOLS:
                                trajectory.append(tc["name"])

    return {
        "intent": final_response.intent if final_response else "out_of_scope",
        "response": final_response.response if final_response else "",
        "trajectory": trajectory,
    }


async def main():
    results = await ls_client.aevaluate(
        experiment_agent_function,
        data=DATASET_NAME,
        evaluators=evaluators,
        experiment_prefix="Base Case - Sonnet 4.6",
        description="Baseline evaluation run.",
        max_concurrency=1,
    )
    print(results)


asyncio.run(main())
