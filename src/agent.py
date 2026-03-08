"""
Stock helper agent: uses tools to fetch price, MACD, MAs, RSI, Bollinger, ATR and writes analysis via LLM.
"""
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import MemorySaver

from middleware import TimingMiddleware
from prompts import STOCK_HELPER_PROMPT
from tools import (
    get_current_time,
    get_stock_indicators,
    get_stock_news,
    get_stock_price,
)


def create_stock_agent(api_key: str):
    """Build the stock helper ReAct agent with DeepSeek and stock tools."""
    llm = ChatDeepSeek(
        model="deepseek-chat",
        api_key=api_key,
        base_url="https://api.deepseek.com",
    )
    tools = [get_stock_price, get_stock_indicators, get_stock_news, get_current_time]
    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=STOCK_HELPER_PROMPT,
        middleware=[TimingMiddleware()],
        checkpointer=MemorySaver(),
    )
