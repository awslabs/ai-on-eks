# Agent-with-Tools — Sandbox as a Tool Blueprint

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Components](#components)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [How it works](#how-it-works)
- [Adding a new tool](#adding-a-new-tool)
- [Egress tiers](#egress-tiers)
- [Conformance testing](#conformance-testing)
- [Cleanup](#cleanup)
- [Files in this directory](#files-in-this-directory)

## Overview

This blueprint demonstrates the production-common pattern where a **long-lived agent process** invokes **ephemeral sandboxes per tool call** — the inverse of the [reference agent](../) where the agent *is* the sandbox.

In production agent platforms (Modal, E2B, Daytona, Anthropic Code Execution, OpenAI Agents SDK), the agent is a persistent process that spins up isolated execution environments on demand. This blueprint replicates that architecture on EKS using the same agent-sandbox CRDs from the reference blueprint.

**OpenWebUI** provides the user-facing chat interface — a familiar UI for anyone who's worked with Ollama or local LLM deployments. The agent process receives messages from OpenWebUI, reasons with a model (Amazon Bedrock Claude), and invokes sandbox-backed tools when code execution or data analysis is needed.

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│ User browser                                                   │
└────────────────┬───────────────────────────────────────────────┘
                 │ HTTPS
┌────────────────┴───────────────────────────────────────────────┐
│ EKS cluster                                                    │
│                                                                │
│  ┌──────────────────┐     ┌────────────────────────────────┐   │
│  │ OpenWebUI        │────▶│ Agent process                  │   │
│  │ (unsandboxed)    │     │ (unsandboxed; long-lived)      │   │
│  │ port 8080        │     │   - calls Bedrock Claude       │   │
│  └──────────────────┘     │   - runs tool calls in sandboxes│  │
│                           │     via the agent-sandbox SDK  │   │
│                           └──┬─────────────────────────────┘   │
│                              │                                 │
│           ┌──────────────────┼─────────────────────┐           │
│           ▼                  ▼                     ▼           │
│    ┌──────────────┐   ┌──────────────┐    ┌──────────────┐    │
│    │ Sandbox      │   │ Sandbox      │    │ Sandbox      │    │
│    │ (code exec)  │   │ (data        │    │ (future)     │    │
│    │ runtime:     │   │  analysis)   │    │              │    │
│    │ gvisor/runc  │   │ gvisor/runc  │    │              │    │
│    │ ephemeral    │   │ session-     │    │              │    │
│    │              │   │ scoped       │    │              │    │
│    └──────────────┘   └──────────────┘    └──────────────┘    │
└────────────────────────────────────────────────────────────────┘
```

The agent process and OpenWebUI run as normal unsandboxed pods. The sandboxes are the tools the agent invokes — each gets gVisor isolation (Standard EKS) or runc namespace isolation (Auto Mode) and the same FQDN egress controls from the [egress example](../egress/).

## Components

| Component | Role | Image |
|-----------|------|-------|
| OpenWebUI | User-facing chat interface | `ghcr.io/open-webui/open-webui:latest` |
| Agent process | Tool orchestrator — receives chat, calls Bedrock, invokes sandboxes | `python:3.12-slim` (with agent code via ConfigMap) |
| Code-execution sandbox | Ephemeral Python/shell execution environment | `python:3.12-slim` (base blueprint's shared [`sandbox-python`](../manifests/sandbox-python-runc.yaml) template) |
| Data-analysis sandbox | Python sandbox that installs pandas/numpy/matplotlib on first use | `python:3.12-slim` (same shared `sandbox-python` template) |

Both tool sandboxes run in the base blueprint's credential-free `sandbox-python-{runc,gvisor}` SandboxTemplate. This blueprint only adds the warm pools its tool calls check out from ([`manifests/sandbox-warm-pools.yaml`](manifests/sandbox-warm-pools.yaml)).

## Prerequisites

- The [agent-sandbox infrastructure](../../../infra/agent-sandbox/) deployed.
- The [egress example](../egress/) applied (provides FQDN enforcement + Bedrock IRSA role).
- `kubectl` configured against the cluster.
- `BEDROCK_ROLE_ARN` — the IAM role ARN with Bedrock invoke permissions (echoed by `egress/install.sh`).

## Quick Start

```bash
cd blueprints/agent-sandbox/agent-with-tools
./install.sh
```

The installer:
1. Auto-detects compute mode (Standard EKS vs. Auto Mode)
2. Applies the base blueprint's shared `sandbox-python` template and this blueprint's warm pools for both tools (code-exec + data-analysis)
3. Deploys the agent process with IRSA credentials
4. Deploys OpenWebUI with the agent as its backend
5. Applies egress policies scoped to each component's needs

After install completes, reach the chat UI over a local port-forward. The
OpenWebUI service is `ClusterIP` by design — it is not exposed publicly,
because it proxies Bedrock and can drive code execution in the sandboxes.

```bash
# Forward the UI to your machine
kubectl -n agent-sandboxes port-forward svc/openwebui 8080:8080

# Open http://localhost:8080, create the admin account (auth is on), and chat
```

> Exposing the UI publicly is opt-in. If you need a shared endpoint, keep
> `WEBUI_AUTH=true` and front it with an internal/source-ranged LoadBalancer or
> an authenticated Ingress — don't switch the Service back to a public
> `LoadBalancer`.

## How it works

### Tool-calling loop

1. User sends a message via OpenWebUI
2. OpenWebUI forwards to the agent's OpenAI-compatible API endpoint
3. Agent calls Bedrock Claude with the message + tool definitions
4. If Claude requests a tool call:
   - **code_execute**: Agent creates/reuses a code-execution sandbox, writes the code into it and runs it, returns stdout/stderr
   - **data_analysis_execute**: Agent creates/reuses a data-analysis sandbox, installs pandas/numpy/matplotlib on the first call in that sandbox (a minute or two), runs the snippet, returns stdout/stderr
5. Agent returns the final response to OpenWebUI

### Talking to sandboxes: the agent-sandbox SDK

The agent uses the official [agent-sandbox Python SDK](https://github.com/kubernetes-sigs/agent-sandbox/tree/main/clients/python/agentic-sandbox-client) (`k8s-agent-sandbox`) for every sandbox operation. The core of `agent/tools.py` is:

```python
client = SandboxClient(
    connection_config=SandboxdInClusterConnectionConfig(
        mode="in-cluster-pod-ip", auth_token=SecretStr(os.environ["SANDBOXD_TOKEN"])
    ),
    cleanup=True,
)
sandbox = client.create_sandbox(warmpool="sandbox-code-exec-gvisor-pool", namespace="agent-sandboxes")
sandbox.files.write("run_code.py", code)
result = sandbox.commands.run("python run_code.py", command_timeout=60)
```

`create_sandbox` checks a sandbox out of the warm pool through a SandboxClaim. `files.write` and `commands.run` go to [sandboxd](https://github.com/kubernetes-sigs/agent-sandbox/blob/main/packages/sandboxd/USER_GUIDE.md), the runtime daemon the shared `sandbox-python` template runs inside each sandbox. The agent connects to the sandbox's pod IP directly, so it needs no `kubectl`, no `pods/exec` permission, and no port-forward. Its Role only covers SandboxClaims and Sandboxes.

Access to sandboxd is restricted two ways:
- **Network:** the base blueprint's `sandbox-python-ingress` NetworkPolicy admits the sandboxd ports only from pods labeled `sandbox-python/client: "true"`, which the agent carries.
- **Token:** sandboxd requires a bearer token. `install.sh` creates it in the `sandbox-python-auth` Secret. The agent gets the token, and the sandboxes get only its SHA-256 digest, so code running in a sandbox can't recover it.

### Sandbox lifecycle

- **Code-execution sandboxes** are created per conversation and reused for its tool calls. The SDK deletes the claims it created when the agent exits.
- **Data-analysis sandboxes** reuse the same sandbox pod across tool calls within a session (avoiding repeated cold starts), but each call runs a fresh Python interpreter — variables and imports do **not** persist between calls, so each snippet must be self-contained. (A kernel-backed sandbox that preserves interpreter state across calls is a possible future enhancement.)

Both sandbox types use the same security posture as the reference agent: `readOnlyRootFilesystem`, `runAsNonRoot`, `capabilities.drop: [ALL]`, writable workspace via emptyDir, FQDN egress allowlist.

## Adding a new tool

To add a third tool (e.g., browser automation, shell access):

1. **Add a warm pool** — add a `SandboxWarmPool` to `manifests/sandbox-warm-pools.yaml`. If plain Python is enough, point it at the shared `sandbox-python-__TIER__` template. If the tool needs a different image, add a new SandboxTemplate (copy [`../manifests/sandbox-python-runc.yaml`](../manifests/sandbox-python-runc.yaml) and its gVisor twin) and point the pool at that.
2. **Add the tool definition** — edit `agent/tools.py` to add the tool's schema and an execution function that calls `_get_sandbox(...)` with the new pool and then `sandbox.commands.run(...)`
3. **Update egress** — if the new tool needs FQDN access beyond package registries, apply another allowlist from [`../egress/manifests/allowlists/`](../egress/manifests/allowlists/) or add one to `manifests/egress/`

The agent discovers tools from `tools.py` at startup. No other wiring needed.

## Egress tiers

This blueprint uses three egress tiers:

| Component | Tier label | Allowed destinations |
|-----------|-----------|---------------------|
| Agent process | `egress-tier: agent` | Bedrock, STS, OpenWebUI (cluster-internal) |
| Code-exec sandbox | `egress-tier: sandbox`, `allowlist: package-registries` | Package registries (PyPI, npm, Maven Central, Go proxy, crates.io, RubyGems) |
| Data-analysis sandbox | `egress-tier: sandbox`, `allowlist: package-registries` | Same as code-exec |
| OpenWebUI | `egress-tier: ui` | Agent (cluster-internal only) |

The agent's egress is broader than the sandboxes' — it needs to reach Bedrock. The sandboxes only need package registries for dependency installation, and get them from the egress example's shared [`package-registries`](../egress/manifests/allowlists/) allowlist, which the `sandbox-python` template opts into with its `allowlist: package-registries` label. OpenWebUI only talks to the agent (no external egress).

## Conformance testing

```bash
BEDROCK_ROLE_ARN=arn:aws:iam::<account>:role/<role> ./conformance.sh
```

The conformance test validates:
1. User message → agent reasons → code-execution tool invoked → sandbox runs → output returned
2. User message → agent invokes data-analysis tool → sandbox runs snippet → output returned
3. Sandbox egress is restricted (non-allowlisted FQDN blocked)

## Cleanup

```bash
./install.sh uninstall
```

Removes all blueprint-specific resources (agent deployment, OpenWebUI, warm pools, sandbox claims, configmaps). Does not touch the platform infra or the egress example's policies, and leaves the shared `sandbox-python` templates and `package-registries` allowlist in place because other workloads may use them.

## Files in this directory

| File / subdirectory | Purpose |
|------|---------|
| `install.sh` | Mode-aware installer (deploy/uninstall) |
| `conformance.sh` | End-to-end conformance test |
| `agent/agent_server.py` | Agent process — OpenAI-compatible API server with tool-calling loop |
| `agent/tools.py` | Tool definitions and sandbox execution logic |
| `agent/requirements.txt` | Python dependencies for the agent process |
| `manifests/agent-deployment.yaml` | Agent Deployment + Service |
| `manifests/openwebui-deployment.yaml` | OpenWebUI Deployment + Service + PVC |
| `manifests/sandbox-warm-pools.yaml` | Warm pools for both tools (`__TIER__` rendered by `install.sh`), pointing at the base blueprint's shared `sandbox-python` template |
| `manifests/egress/` | Egress policies for the agent and OpenWebUI (sandboxes use the base egress example's `package-registries` allowlist) |
| `README.md` | This file |

Used from the base blueprint: [`../manifests/sandbox-python-runc.yaml`](../manifests/sandbox-python-runc.yaml), [`../manifests/sandbox-python-gvisor.yaml`](../manifests/sandbox-python-gvisor.yaml), and [`../egress/manifests/allowlists/{cilium,anp}/package-registries.yaml`](../egress/manifests/allowlists/).

> SandboxClaims are rendered dynamically by `agent/tools.py` at tool-call time (they check out from the warm pools above), so there are no standalone claim manifests.
