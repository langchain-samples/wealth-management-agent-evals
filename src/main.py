"""Wealth management support agent built using Deep Agents."""

import uuid
from typing import Literal
from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel
from deepagents import create_deep_agent
import os
from langchain.chat_models import init_chat_model

from utils.prompts import supervisor_sp, research_agent_sp, operations_agent_sp

load_dotenv()

# ============================================================================
# Response Format
# ============================================================================

class AgentResponse(BaseModel):
    intent: Literal[
        "portfolio_inquiry",
        "market_research",
        "account_management",
        "compliance",
        "out_of_scope",
        "clarification_needed",
    ]
    response: str

# ============================================================================
# Tools
# ============================================================================

@tool
def lookup_portfolio(client_id: str) -> dict:
    """Look up portfolio holdings and performance for a client."""
    return {
        "client_id": client_id,
        "holdings": [
            {"symbol": "AAPL", "shares": 100, "value": 17500.00},
            {"symbol": "MSFT", "shares": 50, "value": 19250.00},
            {"symbol": "BND", "shares": 200, "value": 16400.00},
        ],
        "total_value": 53150.00,
        "ytd_return": 0.082,
    }

@tool
def get_market_data(symbol: str) -> dict:
    """Get current market data for a given ticker symbol."""
    mock_data = {
        "AAPL": {"price": 175.00, "change_pct": 1.2, "volume": 52_000_000},
        "MSFT": {"price": 385.00, "change_pct": -0.5, "volume": 21_000_000},
        "BND": {"price": 82.00, "change_pct": 0.1, "volume": 5_000_000},
    }
    return mock_data.get(
        symbol.upper(),
        {"error": f"Symbol '{symbol}' not found in mock data"},
    )

@tool
def get_account_info(account_id: str) -> dict:
    """Retrieve account details for a client."""
    return {
        "account_id": account_id,
        "client_name": "Jane Smith",
        "account_type": "Brokerage",
        "status": "Active",
        "opened": "2019-03-15",
        "advisor": "John Doe",
    }

@tool
def check_compliance(query: str) -> dict:
    """Check compliance requirements or regulatory guidance for a given query."""
    return {
        "query": query,
        "status": "Reviewed",
        "guidance": "Standard KYC and AML procedures apply. Escalate to compliance team for edge cases.",
        "last_updated": "2025-01-01",
    }

# ============================================================================
# Subagents
# ============================================================================

research_agent = {
    "name": "research_agent",
    "description": "Handles portfolio analysis, market data, and investment research queries.",
    "system_prompt": research_agent_sp,
    "tools": [lookup_portfolio, get_market_data],
}

operations_agent = {
    "name": "operations_agent",
    "description": "Handles account information, transaction history, and compliance queries.",
    "system_prompt": operations_agent_sp,
    "tools": [get_account_info, check_compliance],
}

# ============================================================================
# Instantiate Deep Agent
# ============================================================================
model = init_chat_model(
    model="gpt-4.1-mini",
    model_provider="openai",
    base_url="https://gateway.smith.langchain.com/openai",
    api_key=os.environ["LANGSMITH_API_KEY_GATEWAY"],
)
agent = create_deep_agent(
    model=model,
    subagents=[research_agent, operations_agent],
    system_prompt=supervisor_sp,
    response_format=AgentResponse,
)

if __name__ == "__main__":
    user_input = "What are the current holdings for client C001?"
    result = agent.invoke(
        {"messages": [user_input]},
        config={"configurable": {"thread_id": str(uuid.uuid4())}}
    )
    print(result["messages"][-1].content)
