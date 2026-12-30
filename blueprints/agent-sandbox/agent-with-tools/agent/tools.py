"""Sandbox-backed tool definitions for the agent-with-tools blueprint.

Each tool maps a function-call schema (OpenAI-compatible) to code that
runs inside an agent-sandbox Sandbox. Sandboxes are created and driven
through the agent-sandbox Python SDK (`k8s-agent-sandbox`): the SDK
checks a sandbox out of a SandboxWarmPool, then talks to the sandboxd
runtime inside it to write files and run commands.

Every tool call gets its own sandbox: claim one, run the code, delete
the claim. Nothing carries over between calls. Each claim also has an
expiry (SANDBOX_TTL_SECONDS), so the controller deletes it even if the
agent crashes before it can.

The agent runs in the same cluster as the sandboxes, so it connects
straight to each sandbox's pod IP (SandboxdInClusterConnectionConfig).
The base blueprint's sandbox-python-ingress NetworkPolicy only admits
pods labeled `sandbox-python/client: "true"`, and sandboxd requires the
bearer token from the `sandbox-python-auth` Secret.

Adding a new tool:
  1. Define a TOOL_SCHEMA dict (OpenAI function-calling format).
  2. Implement an execute_<tool_name>(args, session_id) function that
     calls _run_in_sandbox(...) and returns the output string.
  3. Register it in the TOOLS dict at the bottom of this file.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
from typing import Any

from k8s_agent_sandbox import SandboxClient
from k8s_agent_sandbox.models import SandboxdInClusterConnectionConfig
from pydantic import SecretStr

logger = logging.getLogger(__name__)

NS = os.environ.get("SANDBOX_NAMESPACE", "agent-sandboxes")

# The warm pool both tools check out from (manifests/sandbox-warm-pools.yaml).
SANDBOX_POOL = os.environ.get("SANDBOX_POOL", "agent-with-tools-pool")

# Labels on every SandboxClaim this agent creates. install.sh uninstall
# and conformance.sh select claims by `agent-sandbox/managed-by`.
CLAIM_LABELS = {"agent-sandbox/managed-by": "agent-with-tools"}

# Seconds a single code snippet may run before sandboxd kills it.
COMMAND_TIMEOUT = 60
# Output caps enforced by sandboxd (--execute-max-{stdout,stderr}-limit-bytes
# in the sandbox-python templates). Used only in the message to the model.
STDOUT_LIMIT_BYTES = 65536
STDERR_LIMIT_BYTES = 16384
# sandboxd rejects output over its limits; the SDK surfaces that as this error.
_TRUNCATED_MESSAGE = "sandboxd truncated the command output"
# Upper bound on a claim's life. The agent deletes each claim as soon as
# its call finishes; this expiry is the backstop if the agent dies first.
SANDBOX_TTL_SECONDS = int(os.environ.get("SANDBOX_TTL_SECONDS", "600"))

# One SDK client for the process.
_client = SandboxClient(
    connection_config=SandboxdInClusterConnectionConfig(
        mode="in-cluster-pod-ip",
        auth_token=SecretStr(os.environ["SANDBOXD_TOKEN"]),
    ),
)


def _format_result(result) -> str:
    """Render an SDK ExecutionResult the way the model sees tool output."""
    parts = []
    if result.stdout.strip():
        parts.append(result.stdout.strip())
    if result.stderr.strip():
        parts.append(f"[stderr]: {result.stderr.strip()}")
    if result.timed_out:
        parts.append(f"[timed out after {COMMAND_TIMEOUT}s]")
    elif result.exit_code != 0:
        parts.append(f"[exit code: {result.exit_code}]")
    return "\n".join(parts) if parts else "(no output)"


def _run_in_sandbox(tool: str, role: str, command: str, files: dict[str, str] | None = None) -> str:
    """Claim a sandbox, run `command` in it, and delete the claim.

    `files` maps workspace-relative paths to contents, written before the
    command runs. Logs one structured `TOOL_EXEC` line per call (tool,
    claim, status, exit code), never the output itself, so operators and
    conformance.sh can see what ran.
    """
    sandbox = _client.create_sandbox(
        warmpool=SANDBOX_POOL,
        namespace=NS,
        labels={**CLAIM_LABELS, "agent-sandbox/role": role},
        shutdown_after_seconds=SANDBOX_TTL_SECONDS,
    )
    claim = sandbox.claim_name
    record = {"tool": tool, "claim": claim}
    try:
        for path, content in (files or {}).items():
            sandbox.files.write(path, content)
        try:
            result = sandbox.commands.run(
                command, timeout=COMMAND_TIMEOUT + 30, command_timeout=COMMAND_TIMEOUT
            )
        except RuntimeError as e:
            if _TRUNCATED_MESSAGE not in str(e):
                raise
            record.update(status="output_too_large")
            return (
                "ERROR: the command produced more output than the sandbox returns "
                f"(limits: {STDOUT_LIMIT_BYTES // 1024} KiB stdout, "
                f"{STDERR_LIMIT_BYTES // 1024} KiB stderr), so no output was kept. "
                "Print a summary instead, for example df.head(), len(rows), or "
                "aggregate values."
            )
        record.update(
            status="timed_out" if result.timed_out else "ok",
            exit_code=result.exit_code,
        )
        return _format_result(result)
    except Exception:
        record.setdefault("status", "error")
        raise
    finally:
        logger.info("TOOL_EXEC %s", json.dumps(record))
        sandbox.terminate()


# ---------------------------------------------------------------------------
# Code Execution Tool
# ---------------------------------------------------------------------------

CODE_EXEC_SCHEMA = {
    "type": "function",
    "function": {
        "name": "code_execute",
        "description": (
            "Execute Python or shell code in an isolated sandbox environment. "
            "The sandbox has Python 3.12 with pip available. Code runs in a "
            "secure, isolated container with restricted network access "
            "(only package registries such as PyPI are reachable, for package "
            "installs). Each call runs in a fresh sandbox, so files and "
            "installed packages do not carry over between calls. Use this for "
            "computations, data processing, file manipulation, or running scripts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The Python code to execute.",
                },
                "language": {
                    "type": "string",
                    "enum": ["python", "shell"],
                    "description": "The language of the code. Defaults to python.",
                    "default": "python",
                },
            },
            "required": ["code"],
        },
    },
}


def execute_code(args: dict[str, Any], session_id: str) -> str:
    """Run Python or shell code in a fresh sandbox."""
    code = args.get("code", "")
    if args.get("language", "python") == "shell":
        return _run_in_sandbox("code_execute", "code-exec", code)
    return _run_in_sandbox(
        "code_execute", "code-exec", "python run_code.py", files={"run_code.py": code}
    )


# ---------------------------------------------------------------------------
# Data Analysis Execution Tool
# ---------------------------------------------------------------------------

DATA_ANALYSIS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "data_analysis_execute",
        "description": (
            "Execute Python code in a data-analysis sandbox with numpy, pandas, "
            "and matplotlib preinstalled. Use this for data analysis, "
            "computation, and plotting. Each call runs in a fresh sandbox — "
            "variables, imports, and files do NOT carry over between calls, so "
            "include everything a snippet needs (imports, data setup) in the "
            "same call."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The Python code to execute.",
                },
            },
            "required": ["code"],
        },
    },
}


def execute_data_analysis(args: dict[str, Any], session_id: str) -> str:
    """Run a self-contained data-analysis snippet in a fresh sandbox.

    The shared sandbox-python template preinstalls pinned numpy, pandas,
    and matplotlib, so the snippet runs without a pip install.
    """
    return _run_in_sandbox(
        "data_analysis_execute",
        "data-analysis",
        f"python {shlex.quote('analysis_cell.py')}",
        files={"analysis_cell.py": args.get("code", "")},
    )


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------

TOOLS = {
    "code_execute": {
        "schema": CODE_EXEC_SCHEMA,
        "execute": execute_code,
    },
    "data_analysis_execute": {
        "schema": DATA_ANALYSIS_SCHEMA,
        "execute": execute_data_analysis,
    },
}


def get_tool_schemas() -> list[dict]:
    """Return the list of tool schemas for the model's function-calling interface."""
    return [t["schema"] for t in TOOLS.values()]


def execute_tool(tool_name: str, args: dict[str, Any], session_id: str) -> str:
    """Dispatch a tool call to the appropriate executor."""
    tool = TOOLS.get(tool_name)
    if tool is None:
        return f"ERROR: Unknown tool '{tool_name}'"
    try:
        return tool["execute"](args, session_id)
    except Exception as e:
        logger.exception("Tool execution failed: %s", tool_name)
        return f"ERROR: Tool '{tool_name}' failed: {type(e).__name__}: {e}"
