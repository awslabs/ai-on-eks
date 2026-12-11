"""Sandbox-backed tool definitions for the agent-with-tools blueprint.

Each tool maps a function-call schema (OpenAI-compatible) to code that
runs inside an agent-sandbox Sandbox. Sandboxes are created and driven
through the agent-sandbox Python SDK (`k8s-agent-sandbox`): the SDK
checks a sandbox out of a SandboxWarmPool, then talks to the sandboxd
runtime inside it to write files and run commands.

The agent runs in the same cluster as the sandboxes, so it connects
straight to each sandbox's pod IP (SandboxdInClusterConnectionConfig).
The base blueprint's sandbox-python-ingress NetworkPolicy only admits
pods labeled `sandbox-python/client: "true"`, and sandboxd requires the
bearer token from the `sandbox-python-auth` Secret.

Adding a new tool:
  1. Define a TOOL_SCHEMA dict (OpenAI function-calling format).
  2. Implement an execute_<tool_name>(args, session_id) function that
     gets a sandbox with _get_sandbox(...) and returns the output string.
  3. Register it in the TOOLS dict at the bottom of this file.
"""

from __future__ import annotations

import logging
import os
import shlex
import threading
from typing import Any

from k8s_agent_sandbox import SandboxClient
from k8s_agent_sandbox.models import SandboxdInClusterConnectionConfig
from pydantic import SecretStr

logger = logging.getLogger(__name__)

NS = os.environ.get("SANDBOX_NAMESPACE", "agent-sandboxes")
TIER = os.environ.get("SANDBOX_TIER", "runc")

# Warm pools the tools check out from (manifests/sandbox-warm-pools.yaml).
# Both pools reference the base blueprint's shared sandbox-python template.
SANDBOX_POOL_CODE = os.environ.get("SANDBOX_POOL_CODE", f"sandbox-code-exec-{TIER}-pool")
SANDBOX_POOL_DATA_ANALYSIS = os.environ.get(
    "SANDBOX_POOL_DATA_ANALYSIS", f"sandbox-data-analysis-{TIER}-pool"
)

# Labels on every SandboxClaim this agent creates. install.sh uninstall
# and conformance.sh select claims by `agent-sandbox/managed-by`.
CLAIM_LABELS = {"agent-sandbox/managed-by": "agent-with-tools"}

# Libraries the data-analysis tool installs on first use in each sandbox
# (the shared sandbox-python template ships plain Python).
DATA_ANALYSIS_PACKAGES = ["numpy", "pandas", "matplotlib"]

# Seconds a single code snippet may run before sandboxd kills it.
COMMAND_TIMEOUT = 60
# Seconds the first data-analysis call may spend installing libraries.
INSTALL_TIMEOUT = 300

# One SDK client for the process. cleanup=True deletes the claims it
# created when the agent exits.
_client = SandboxClient(
    connection_config=SandboxdInClusterConnectionConfig(
        mode="in-cluster-pod-ip",
        auth_token=SecretStr(os.environ["SANDBOXD_TOKEN"]),
    ),
    cleanup=True,
)

# One sandbox per (tool, conversation). Reusing it within a conversation
# avoids a checkout per call. Each call still runs a fresh `python`
# process, so interpreter state (variables, imports) does not carry over.
_sandboxes: dict[tuple[str, str], Any] = {}
_sandboxes_lock = threading.Lock()
_ready_for_analysis: set[tuple[str, str]] = set()


def _get_sandbox(tool: str, warmpool: str, session_id: str, role: str):
    """Return this conversation's sandbox for `tool`, creating it if needed."""
    key = (tool, session_id)
    with _sandboxes_lock:
        sandbox = _sandboxes.get(key)
        if sandbox is not None and sandbox.is_active:
            return sandbox
        logger.info("Creating %s sandbox from warm pool %s", tool, warmpool)
        sandbox = _client.create_sandbox(
            warmpool=warmpool,
            namespace=NS,
            labels={**CLAIM_LABELS, "agent-sandbox/role": role},
        )
        _sandboxes[key] = sandbox
        _ready_for_analysis.discard(key)
        return sandbox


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


def _run_python(sandbox, filename: str, code: str, env: dict[str, str] | None = None) -> str:
    """Write `code` into the sandbox workspace and run it with python."""
    sandbox.files.write(filename, code)
    result = sandbox.commands.run(
        f"python {shlex.quote(filename)}",
        timeout=COMMAND_TIMEOUT + 30,
        command_timeout=COMMAND_TIMEOUT,
        env=env,
    )
    return _format_result(result)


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
            "secure gVisor-isolated container with restricted network access "
            "(only package registries such as PyPI are reachable, for package "
            "installs). Use this for "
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
    """Run Python or shell code in this conversation's code-exec sandbox."""
    code = args.get("code", "")
    language = args.get("language", "python")
    sandbox = _get_sandbox("code_execute", SANDBOX_POOL_CODE, session_id, "code-exec")

    if language == "shell":
        result = sandbox.commands.run(
            code, timeout=COMMAND_TIMEOUT + 30, command_timeout=COMMAND_TIMEOUT
        )
        return _format_result(result)
    return _run_python(sandbox, "run_code.py", code)


# ---------------------------------------------------------------------------
# Data Analysis Execution Tool
# ---------------------------------------------------------------------------

DATA_ANALYSIS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "data_analysis_execute",
        "description": (
            "Execute Python code in a data-analysis sandbox with common data "
            "science libraries available (numpy, pandas, matplotlib). Use this "
            "for data analysis, computation, and plotting. The first call in a "
            "conversation installs the libraries and can take a minute or two. "
            "Each call runs "
            "independently — variables and imports do NOT carry over between "
            "calls, so include everything a snippet needs (imports, data setup) "
            "in the same call."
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


def _ensure_data_analysis_libraries(sandbox, key: tuple[str, str]) -> str | None:
    """Install the data-analysis libraries in a sandbox if they're missing.

    pip installs with --user into $HOME=/workspace (an emptyDir), because
    the root filesystem is read-only. Requires egress to PyPI, which the
    package-registries allowlist provides. Returns an error string on
    failure, or None on success.
    """
    if key in _ready_for_analysis:
        return None
    imports = ", ".join(DATA_ANALYSIS_PACKAGES)
    check = sandbox.commands.run(f"python -c {shlex.quote('import ' + imports)}", timeout=60)
    if check.exit_code != 0:
        logger.info("Installing data-analysis libraries: %s", imports)
        install = sandbox.commands.run(
            "python -m pip install --no-cache-dir --disable-pip-version-check --user "
            + " ".join(DATA_ANALYSIS_PACKAGES),
            timeout=INSTALL_TIMEOUT + 30,
            command_timeout=INSTALL_TIMEOUT,
        )
        if install.exit_code != 0:
            return (
                f"ERROR: Failed to install data-analysis libraries ({imports}): "
                f"{install.stderr.strip()[-2000:]}"
            )
    _ready_for_analysis.add(key)
    return None


def execute_data_analysis(args: dict[str, Any], session_id: str) -> str:
    """Run Python code in this conversation's data-analysis sandbox.

    The sandbox is reused across calls in a conversation, but each call
    runs a fresh Python interpreter, so variables, imports, and dataframes
    do NOT persist between calls. Each snippet must be self-contained.
    """
    key = ("data_analysis_execute", session_id)
    sandbox = _get_sandbox(
        "data_analysis_execute", SANDBOX_POOL_DATA_ANALYSIS, session_id, "data-analysis"
    )
    install_error = _ensure_data_analysis_libraries(sandbox, key)
    if install_error:
        return install_error
    # MPLBACKEND=Agg: headless matplotlib (no display in the sandbox).
    return _run_python(sandbox, "analysis_cell.py", args.get("code", ""), env={"MPLBACKEND": "Agg"})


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
