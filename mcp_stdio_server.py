#!/usr/bin/env python3
"""
HoldOn Coach Decoupled stdio MCP Server (Week 12 Standard Transport).

Speaks newline-delimited JSON-RPC 2.0 over stdin/stdout (diagnostic logs go strictly to stderr),
exposing `HoldOnMCPServer` (`initialize`, `tools/list`, `tools/call`, `resources/list`, `resources/read`).

Usage:
    python mcp_stdio_server.py [--user-id <uid>] [--agent-role SUPERVISOR_AGENT]
"""

import argparse
import io
import json
import os
import sys

# Ensure all accidental prints during module import or tool execution go to stderr,
# keeping stdout 100% pure JSON-RPC 2.0 frames.
_REAL_STDOUT = sys.stdout
if hasattr(_REAL_STDOUT, "reconfigure"):
    _REAL_STDOUT.reconfigure(encoding="utf-8", line_buffering=True)
sys.stdout = sys.stderr

import mcp_protocol  # noqa: E402
import server  # noqa: E402


def _build_auth_ctx(user_id: str, agent_role: str) -> dict:
    uid = str(user_id or os.environ.get("HOLDON_MCP_USER_ID") or "").strip()
    headers = {}
    if uid:
        tok = server.issue_auth_jwt(uid, "user")
        headers = {"Authorization": f"Bearer {tok}", "X-User-Id": uid}
    return {
        "sessionUserId": uid,
        "agentRole": mcp_protocol.normalize_agent_role(agent_role),
        "headers": headers,
    }


def _write_frame(obj):
    if obj is None:
        return
    _REAL_STDOUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


def main():
    parser = argparse.ArgumentParser(description="HoldOn Coach MCP stdio server")
    parser.add_argument("--user-id", default="", help="Optional authenticated user_id for stdio session")
    parser.add_argument("--agent-role", default="SUPERVISOR_AGENT", help="Default MCP agent role")
    args = parser.parse_args()

    default_auth = _build_auth_ctx(args.user_id, args.agent_role)
    stdin_stream = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin

    for raw_line in stdin_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req_obj = json.loads(line)
        except Exception as exc:
            _write_frame(mcp_protocol.jsonrpc_error(None, mcp_protocol.PARSE_ERROR, f"Parse error: {exc}"))
            continue

        try:
            resp_obj = server.MCP_SERVER.handle_jsonrpc(req_obj, auth_ctx=default_auth)
            _write_frame(resp_obj)
        except Exception as exc:
            req_id = req_obj.get("id") if isinstance(req_obj, dict) else None
            _write_frame(mcp_protocol.jsonrpc_error(req_id, mcp_protocol.INTERNAL_ERROR, f"Internal stdio dispatch error: {exc}"))


if __name__ == "__main__":
    main()
