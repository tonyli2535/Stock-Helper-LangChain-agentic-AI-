"""
Middleware for the stock helper agent: monitors time taken for model and tool calls.
"""
import time
from collections.abc import Callable

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import ToolMessage


class TimingMiddleware(AgentMiddleware[AgentState, None, object]):
    """Middleware that logs elapsed time for each model call and tool call."""

    def __init__(self) -> None:
        super().__init__()
        self.tools: list = []

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Wrap model execution and log elapsed time."""
        start = time.perf_counter()
        try:
            response = handler(request)
            elapsed = (time.perf_counter() - start) * 1000
            print(f"[Timing] Model call: {elapsed:.0f} ms")
            return response
        except Exception:
            elapsed = (time.perf_counter() - start) * 1000
            print(f"[Timing] Model call (failed): {elapsed:.0f} ms")
            raise

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage],
    ) -> ToolMessage:
        """Wrap tool execution and log elapsed time."""
        tool_name = request.tool_call.get("name", "unknown")
        start = time.perf_counter()
        try:
            result = handler(request)
            elapsed = (time.perf_counter() - start) * 1000
            print(f"[Timing] Tool call '{tool_name}': {elapsed:.0f} ms")
            return result
        except Exception:
            elapsed = (time.perf_counter() - start) * 1000
            print(f"[Timing] Tool call '{tool_name}' (failed): {elapsed:.0f} ms")
            raise
