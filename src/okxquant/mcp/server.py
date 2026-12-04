"""JSON-RPC 2.0 MCP Server exposing HarnessRunner tools under identical server guardrails."""

from __future__ import annotations

import json
import sys
import uuid
from typing import Any, TextIO

from okxquant import __version__
from okxquant.harness.models import AgentAction, ToolStatus
from okxquant.harness.runner import HarnessRunner
from okxquant.harness.tools import ToolScope


class HarnessMcpServer:
    """Thin MCP server delegating every tool call directly into HarnessRunner.

    Guarantees that external MCP clients (IDE agents, CLI assistants) inherit the exact same
    server-side budget enforcement, sealed holdout clipping, DSL complexity gates, and SQLite
    audit logging as the built-in research loop.
    """

    def __init__(self, runner: HarnessRunner, *, mission_id: str) -> None:
        self._runner = runner
        self._mission_id = mission_id

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 message and return response dict (or None for notifications)."""
        req_id = request.get("id")
        method = str(request.get("method", ""))
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "okx-quant-agent-harness",
                        "version": __version__,
                    },
                },
            }

        if method == "tools/list":
            tools = self._runner.registry.export_mcp_tools(scope=ToolScope.RESEARCH)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": tools},
            }

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            raw_args = params.get("arguments") or {}
            if not isinstance(raw_args, dict):
                return self._error(req_id, -32602, "Tool arguments must be a JSON object")

            action_id = f"MCP-{uuid.uuid4().hex[:10]}"
            action = AgentAction(
                action_id=action_id,
                tool=tool_name,
                args=raw_args,
                reason=f"MCP tools/call invocation for {tool_name}",
            )
            # External MCP clients manage their own LLM; server tracks visible tool actions
            result = self._runner.execute_action(
                self._mission_id, action, count_model_call=False
            )
            is_error = result.status is not ToolStatus.OK
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": is_error,
                    "content": [
                        {
                            "type": "text",
                            "text": result.model_dump_json(indent=2),
                        }
                    ],
                },
            }

        return self._error(req_id, -32601, f"Method not found: {method!r}")

    def serve_stdio(
        self,
        *,
        stdin: TextIO = sys.stdin,
        stdout: TextIO = sys.stdout,
    ) -> None:
        """Line-delimited JSON-RPC 2.0 loop over stdio."""
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp: dict[str, Any] | None = self._error(None, -32700, f"Parse error: {exc}")
            else:
                if not isinstance(req, dict):
                    resp = self._error(None, -32600, "Invalid Request")
                else:
                    resp = self.handle_jsonrpc(req)
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        }
