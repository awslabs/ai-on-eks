# Agent-with-Tools — Sandbox as a Tool Blueprint

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Components](#components)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [How it works](#how-it-works)
- [Security boundaries](#security-boundaries)
- [Adding a new tool](#adding-a-new-tool)
- [Conformance testing](#conformance-testing)
- [Cleanup](#cleanup)
- [Files in this directory](#files-in-this-directory)

## Overview

This blueprint demonstrates the production-common pattern where a **long-lived agent process** runs each **tool call in a fresh, isolated sandbox** — the inverse of the [reference agent](../) where the agent *is* the sandbox.

In production agent platforms (Modal, E2B, Daytona, Anthropic Code Execution, OpenAI Agents SDK), the agent is a persistent process that spins up isolated execution environments on demand. This blueprint builds that on EKS with the [agent-sandbox](https://github.com/kubernetes-sigs/agent-sandbox) controller and its official Python SDK.

**OpenWebUI** provides the chat interface. The agent receives messages from OpenWebUI, reasons with Amazon Bedrock (Claude), and runs code in a sandbox when a question needs computation or data analysis.

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│ Your machine: kubectl port-forward svc/openwebui 8080:8080       │
└────────────────┬─────────────────────────────────────────────────┘
                 │
┌────────────────┴─────────────────────────────────────────────────┐
│ EKS cluster — namespace agent-sandboxes                          │
│                                                                  │
│  ┌──────────────┐ :8000 ┌──────────────────────────┐  Bedrock    │
│  │ OpenWebUI    │──────▶│ Agent orchestrator       │───────────▶ │
│  │ (login)      │ only  │  agent-sandbox SDK       │             │
│  └──────────────┘ path  └──┬───────────────────────┘             │
│                            │ 1. SandboxClaim (Kubernetes API)    │
│                            │ 2. files.write / commands.run       │
│                            │    (sandboxd :8080/:9090, token)    │
│                            ▼                                     │
│            ┌───────────────────────────────────┐                 │
│            │ SandboxWarmPool agent-with-tools-pool                │
│            │  sandbox-python (gVisor or runc)  │──▶ PyPI only    │
│            │  sandboxd · numpy/pandas/matplotlib│                │
│            │  one fresh sandbox per tool call  │                 │
│            └───────────────────────────────────┘                 │
└──────────────────────────────────────────────────────────────────┘
```

The agent and OpenWebUI run as normal pods. The sandboxes run model-generated code, so they hold no credentials, use gVisor on Standard EKS (runc on EKS Auto Mode, where gVisor isn't available), and can only reach package registries.

## Components

| Component | Role | Image |
|-----------|------|-------|
| OpenWebUI | Chat interface with login | `ghcr.io/open-webui/open-webui:v0.14.0` |
| Agent orchestrator | Receives chat, calls Bedrock, runs tools through the agent-sandbox SDK | `python:3.12-slim` (agent code via ConfigMap) |
| Tool sandboxes | Run `code_execute` and `data_analysis_execute` calls | `python:3.12-slim` + [sandboxd](https://github.com/kubernetes-sigs/agent-sandbox/blob/main/packages/sandboxd/USER_GUIDE.md), from the base blueprint's shared [`sandbox-python`](../manifests/sandbox-python-runc.yaml) template |

Both tools use the shared `sandbox-python-{runc,gvisor}` template and one warm pool ([`manifests/sandbox-warm-pools.yaml`](manifests/sandbox-warm-pools.yaml)).

## Prerequisites

- The [agent-sandbox infrastructure](../../../infra/agent-sandbox/) deployed, with its platform manifests applied — the namespace, and on Standard EKS the gVisor RuntimeClass and NodePool. See [Apply the Platform Manifests](../../../infra/agent-sandbox/README.md#apply-the-platform-manifests).
- The [egress example](../egress/) applied: `cd ../egress && ./install.sh`.
- `kubectl`, the AWS CLI, `jq`, and `python3` on your machine.
- Bedrock model access in your region for the model you use (default `us.anthropic.claude-sonnet-4-6`).

`install.sh` checks the platform pieces first and stops with a pointer to the setup docs if any are missing.

## Quick Start

```bash
cd blueprints/agent-sandbox/agent-with-tools
./install.sh
```

The installer:
1. Detects the compute mode (Standard EKS → gVisor, Auto Mode → runc) and checks the prerequisites
2. Creates an IAM role for the agent (`<cluster>-<region>-agent-with-tools`) that trusts only its ServiceAccount and is tagged with the cluster's ARN, or uses `AGENT_ROLE_ARN` unchanged if you set it
3. Applies the network policies (see [Security boundaries](#security-boundaries))
4. Creates the sandboxd token Secret, then applies the shared `sandbox-python` template and the warm pool
5. Waits for the warm pool to have a ready sandbox, then deploys the agent and OpenWebUI. It exits with an error and diagnostics if any of these don't become ready

Then open the chat UI over a local port-forward. The OpenWebUI Service is `ClusterIP` by design — it isn't exposed publicly, because it proxies Bedrock and can run code in sandboxes.

```bash
kubectl -n agent-sandboxes port-forward svc/openwebui 8080:8080
# Open http://localhost:8080, create the admin account, and chat
```

Try one prompt per tool:
- *"Use code execution to compute the SHA-256 of 'hello' and show the first 12 characters."*
- *"Use data analysis to build a pandas DataFrame of x = 1..10 and y = x², and print the mean of y."*

> Exposing the UI publicly is opt-in. If you need a shared endpoint, keep
> `WEBUI_AUTH=true` and front it with an internal/source-ranged LoadBalancer or
> an authenticated Ingress — don't switch the Service back to a public
> `LoadBalancer`.

## How it works

### Tool-calling loop

1. You send a message in OpenWebUI, which forwards it to the agent's OpenAI-compatible API.
2. The agent calls Bedrock with the message and the two tool definitions.
3. If the model requests a tool, the agent runs it in a fresh sandbox:
   - **`code_execute`** runs Python or shell code.
   - **`data_analysis_execute`** runs Python with numpy, pandas, and matplotlib already installed.
4. The agent returns the tool output to the model, and the final answer to OpenWebUI.

### Talking to sandboxes: the agent-sandbox SDK

The agent uses the official [agent-sandbox Python SDK](https://github.com/kubernetes-sigs/agent-sandbox/tree/main/clients/python/agentic-sandbox-client) (`k8s-agent-sandbox`). Every tool call in `agent/tools.py` does this:

```python
sandbox = client.create_sandbox(
    warmpool="agent-with-tools-pool", namespace="agent-sandboxes",
    shutdown_after_seconds=600,
)
try:
    sandbox.files.write("run_code.py", code)
    result = sandbox.commands.run("python run_code.py", command_timeout=60)
finally:
    sandbox.terminate()
```

- `create_sandbox` checks a ready sandbox out of the warm pool through a SandboxClaim.
- `files.write` and `commands.run` go to sandboxd inside the sandbox, over the pod network with a bearer token.
- `terminate()` deletes the claim when the call finishes, and the warm pool replaces the sandbox. `shutdown_after_seconds` sets an expiry on the claim, so the controller deletes it even if the agent crashes first.

### Scope: stateless tools

Each call runs in a new sandbox, so variables, imports, and files don't carry over between calls. The tool descriptions tell the model to make each snippet self-contained. A kernel-backed tool that keeps interpreter state across calls (a persistent Jupyter kernel) is out of scope for this blueprint.

The shared template's init container installs pinned numpy, pandas, and matplotlib while a sandbox waits in the pool, so data-analysis calls don't install anything at call time.

## Security boundaries

| Boundary | How it's enforced |
|---|---|
| Who can call the agent | `manifests/agent-ingress.yaml`: only OpenWebUI pods can reach port 8000, so the OpenWebUI login can't be bypassed from another pod. |
| Who can reach sandboxd | The base blueprint's `sandbox-python-ingress.yaml`: only pods labeled `sandbox-python/client: "true"` (the agent) can reach ports 8080/9090. sandboxd also requires the token from the `sandbox-python-auth` Secret; sandboxes hold only its SHA-256 digest. |
| Credentials in sandboxes | None: no ServiceAccount token is mounted and no IAM role is bound. |
| Agent permissions | IAM: Bedrock invoke only, via its own role. Kubernetes: SandboxClaims and Sandboxes in its namespace, no `pods/exec`. |
| Tool output | sandboxd keeps at most 64 KiB of stdout and 16 KiB of stderr per call; larger output returns a short error so the model can print a summary instead. The agent logs each call's status and claim, not its output. |
| Agent egress | Bedrock and STS in the configured region, PyPI, the Kubernetes API, sandboxd. |
| Sandbox egress | The egress example's `package-registries` allowlist only. Sandboxes don't carry `egress-tier: sandbox`, so the reference agent's Bedrock/STS allowlist doesn't apply to them. |
| OpenWebUI egress | DNS and the agent only (`OFFLINE_MODE=true` stops model downloads and update checks). |

Egress is enforced by Cilium on Standard EKS (`manifests/egress/cilium-*.yaml`) and by `ApplicationNetworkPolicy` on Auto Mode (`manifests/egress/anp-*.yaml`). On Auto Mode, `install.sh` renders the CoreDNS and Kubernetes API addresses from the cluster's Service CIDR, and the Bedrock and STS hostnames from the configured region in both modes.

## Adding a new tool

1. **Add the tool definition** — in `agent/tools.py`, add a schema and an `execute_*` function that calls `_run_in_sandbox(...)`, and register it in `TOOLS`. The agent discovers tools at startup.
2. **New image or packages?** If the tool needs more than the shared template provides, add a SandboxTemplate (copy [`../manifests/sandbox-python-runc.yaml`](../manifests/sandbox-python-runc.yaml) and its gVisor twin) and a warm pool for it in `manifests/sandbox-warm-pools.yaml`.
3. **More egress?** Apply another allowlist from [`../egress/manifests/allowlists/`](../egress/manifests/allowlists/) or add one to `manifests/egress/`.

## Conformance testing

```bash
./conformance.sh
```

The test uses the same path as a user: a local port-forward to OpenWebUI, an OpenWebUI account, and chat requests through OpenWebUI's API. Prompts use values derived from a random nonce, so the model can't produce the expected output without running the tool. It checks that:
1. `code_execute` ran: the reply contains the computed value, the agent logged a successful run of that tool, and the sandbox's claim was deleted.
2. `data_analysis_execute` ran with pandas, checked the same way.
3. A pod outside OpenWebUI can reach OpenWebUI but not the agent.
4. From a sandbox, PyPI is reachable and example.com, Bedrock, and STS are blocked.
5. A tool call that prints more than the output limit returns a short error instead of the output.

If you already created an OpenWebUI account in the browser, OpenWebUI won't allow the test to sign up another one. Give the test your account first:

```bash
kubectl -n agent-sandboxes create secret generic agent-with-tools-conformance \
  --from-literal=email='you@example.com' --from-literal=password='your-password'
```

If no account exists yet, the test creates the admin account itself and stores its credentials in that Secret. Any setup failure fails the test.

## Cleanup

```bash
./install.sh uninstall
```

Removes the agent, OpenWebUI, the warm pool and any claims, this blueprint's network policies, and the agent IAM role if it's tagged for this cluster. A role passed in with `AGENT_ROLE_ARN` is left alone. The shared `sandbox-python` templates, their ingress policy and token Secret, and the `package-registries` allowlist stay in place because other workloads may use them.

## Files in this directory

| File / subdirectory | Purpose |
|------|---------|
| `install.sh` | Mode-aware installer (install / uninstall) |
| `conformance.sh` | End-to-end test through OpenWebUI |
| `agent/agent_server.py` | Agent process — OpenAI-compatible API with the tool-calling loop |
| `agent/tools.py` | Tool definitions; runs each call in a sandbox with the agent-sandbox SDK |
| `agent/requirements.txt` | Python dependencies for the agent |
| `manifests/agent-deployment.yaml` | Agent ServiceAccount, Role, Deployment, Service |
| `manifests/agent-ingress.yaml` | Only OpenWebUI may reach the agent |
| `manifests/openwebui-deployment.yaml` | OpenWebUI Deployment, Service, PVC |
| `manifests/sandbox-warm-pools.yaml` | The warm pool both tools claim from (`__TIER__` rendered by `install.sh`) |
| `manifests/egress/cilium-*.yaml` | Agent and OpenWebUI egress on Standard EKS |
| `manifests/egress/anp-*.yaml` | Agent, OpenWebUI, and sandbox DNS egress on Auto Mode |
| `README.md` | This file |

Used from the base blueprint: [`../manifests/sandbox-python-{runc,gvisor}.yaml`](../manifests/), [`../manifests/sandbox-python-ingress.yaml`](../manifests/sandbox-python-ingress.yaml), [`../manifests/iam/bedrock-permissions.template.json`](../manifests/iam/bedrock-permissions.template.json), and [`../egress/manifests/allowlists/{cilium,anp}/package-registries.yaml`](../egress/manifests/allowlists/).
