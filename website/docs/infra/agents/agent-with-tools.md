---
sidebar_label: Agent with Tools
---

# Agent with Tools: sandboxes as tools

This walkthrough deploys a chat agent that runs every tool call in a fresh, isolated sandbox. A long-lived agent process takes messages from [OpenWebUI](https://github.com/open-webui/open-webui), reasons with Amazon Bedrock, and runs code through the [agent-sandbox](https://github.com/kubernetes-sigs/agent-sandbox) Python SDK when a question needs computation or data analysis. It builds on the [Agent Sandbox on EKS](agent-sandbox.md) solution.

The blueprint source is in [`blueprints/agent-sandbox/agent-with-tools`](https://github.com/awslabs/ai-on-eks/tree/main/blueprints/agent-sandbox/agent-with-tools).

## How it works

```mermaid
flowchart LR
    U["You<br/>(port-forward)"] --> W["OpenWebUI<br/>(login)"]
    W -->|"port 8000, only allowed caller"| A["Agent orchestrator<br/>agent-sandbox SDK"]
    A -->|"model calls"| B["Amazon Bedrock"]
    A -->|"1. SandboxClaim"| P["Warm pool<br/>sandbox-python"]
    A -->|"2. run code (sandboxd + token)"| S["Fresh sandbox<br/>gVisor or runc<br/>no credentials"]
    P --> S
    S -->|"package registries only"| R["PyPI"]
```

For each tool call, the agent checks a ready sandbox out of a warm pool, writes the code into it, runs it, and deletes the claim. Nothing carries over between calls. Each claim also has an expiry, so it's deleted even if the agent crashes.

The agent offers two tools:

| Tool | What it runs |
|---|---|
| `code_execute` | Python or shell code |
| `data_analysis_execute` | Python with numpy, pandas, and matplotlib preinstalled |

Both tools are stateless: variables and files don't persist between calls.

## Prerequisites

1. **Deploy the agent-sandbox infrastructure** and apply its platform manifests (namespace, and on Standard EKS the gVisor RuntimeClass and NodePool), as described in [Agent Sandbox on EKS](agent-sandbox.md).
2. **Apply the egress example**, which enables FQDN egress enforcement for your compute mode:
   ```bash
   cd blueprints/agent-sandbox/egress
   ./install.sh
   ```
3. Have `kubectl`, the AWS CLI, `jq`, and `python3` on your machine, and Bedrock model access in your region for `us.anthropic.claude-sonnet-4-6` (or set `BEDROCK_MODEL_ID`).

The blueprint works on both compute modes. Standard EKS runs the sandboxes with gVisor. EKS Auto Mode runs them with runc, because Auto Mode nodes can't install gVisor.

## Deploy

```bash
cd blueprints/agent-sandbox/agent-with-tools
./install.sh
```

The installer checks the prerequisites, creates an IAM role for the agent, applies the network policies and the shared `sandbox-python` template and warm pool, waits for a ready sandbox, and deploys the agent and OpenWebUI. It exits with an error and diagnostics if any step fails.

The agent's role is named `<cluster>-<region>-agent-with-tools` and tagged with the cluster's ARN, so clusters with the same name in different regions don't share it.

To use an existing IAM role instead, set `AGENT_ROLE_ARN`. It must trust `system:serviceaccount:agent-sandboxes:agent-orchestrator-sa` and allow `bedrock:InvokeModel`. The installer doesn't modify it.

## Chat with the agent

OpenWebUI isn't exposed outside the cluster. Forward it to your machine:

```bash
kubectl -n agent-sandboxes port-forward svc/openwebui 8080:8080
```

Open http://localhost:8080 and create the admin account. The first account you create becomes the admin.

Try a prompt for each tool:

- **Code execution:** *"Use code execution to compute the SHA-256 of 'hello' and show the first 12 characters."*
- **Data analysis:** *"Use data analysis to build a pandas DataFrame of x = 1..10 and y = x², and print the mean of y."*

To watch the sandboxes come and go while you chat:

```bash
kubectl -n agent-sandboxes get sandboxclaims -w
```

Each tool call creates a claim and deletes it when the call finishes.

## Verify

The conformance test runs the same OpenWebUI path and checks that each tool actually ran, that only OpenWebUI can reach the agent, and that sandboxes can reach PyPI but not Bedrock, STS, or other sites:

Because you created an OpenWebUI account in the previous step, give the test that account first. OpenWebUI allows only one signup, the first admin:

```bash
kubectl -n agent-sandboxes create secret generic agent-with-tools-conformance \
  --from-literal=email='you@example.com' --from-literal=password='your-password'
./conformance.sh
```

## Security boundaries

- **Sandboxes hold no credentials.** No ServiceAccount token is mounted and no IAM role is bound.
- **Only the agent can drive sandboxes.** A NetworkPolicy admits the sandboxd ports only from the agent, and sandboxd requires a bearer token. Sandboxes hold only the token's SHA-256 digest.
- **Only OpenWebUI can call the agent,** so the OpenWebUI login can't be bypassed from inside the cluster.
- **Tool output is bounded.** Each call keeps at most 64 KiB of output; larger output returns a short error, and the agent logs only each call's status.
- **Egress is allowlisted for every component.** The agent reaches Bedrock, STS, PyPI, and the Kubernetes API. Sandboxes reach package registries. OpenWebUI reaches only the agent.

## Clean up

```bash
./install.sh uninstall
```

This removes the agent, OpenWebUI, the warm pool and claims, the blueprint's network policies, and the IAM role the installer created. The shared `sandbox-python` templates and the egress example stay in place. To remove the egress example and the platform, follow the cleanup steps in [Agent Sandbox on EKS](agent-sandbox.md).
