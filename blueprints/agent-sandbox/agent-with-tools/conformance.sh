#!/bin/bash
# Agent-with-Tools blueprint — end-to-end conformance test.
#
# Drives the documented user path: a local port-forward to OpenWebUI,
# an OpenWebUI account, and chat requests through OpenWebUI's API, which
# forwards them to the agent-orchestrator. Then checks:
#   1. code_execute ran in a sandbox: the reply contains the computed
#      value, the agent logged a successful TOOL_EXEC record for the tool
#      (status ok, exit code 0), and the sandbox's claim was deleted.
#   2. data_analysis_execute, the same way, using pandas.
#   3. Only OpenWebUI can reach the orchestrator: a pod in another
#      namespace can reach OpenWebUI but not the orchestrator.
#   4. Worker egress: from a sandbox, PyPI works; example.com and the
#      regional Bedrock and STS endpoints are blocked.
#   5. Output limit: a tool call that prints more than sandboxd's capture
#      limit returns a short error to the model instead of the output.
#
# The prompts use values derived from a random nonce, so the model can't
# produce the expected output without running the tool.
#
# Run after install.sh has completed:
#   ./conformance.sh
#
# OpenWebUI account: the test signs in with the credentials in the
# agent-with-tools-conformance Secret (keys: email, password). If that
# Secret doesn't exist and OpenWebUI has no users yet, the test creates
# the admin account and stores it there. If you already created an
# account in the browser, OpenWebUI won't allow a second signup, so give
# the test your account first:
#   kubectl -n agent-sandboxes create secret generic agent-with-tools-conformance \
#     --from-literal=email='you@example.com' --from-literal=password='...'
#
# Exits 0 on pass, 1 on any failure (including setup errors).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
INFRA_DIR="$(cd "$SCRIPT_DIR/../../../infra/agent-sandbox" && pwd)"
NS="agent-sandboxes"
CLUSTER_NAME="${CLUSTER_NAME:-agent-sandbox}"
CREDS_SECRET="agent-with-tools-conformance"
PROBE_NS="default"

# Region resolution (same as install.sh)
TFVARS_REGION=""
if [ -f "$INFRA_DIR/terraform/blueprint.tfvars" ]; then
    TFVARS_REGION=$(grep -E '^region\s*=' "$INFRA_DIR/terraform/blueprint.tfvars" \
        | head -1 | awk -F'"' '{print $2}' || echo "")
fi
if [ -n "$TFVARS_REGION" ]; then
    REGION="$TFVARS_REGION"
elif [ -n "${AWS_REGION:-}" ]; then
    REGION="$AWS_REGION"
elif [ -n "${AWS_DEFAULT_REGION:-}" ]; then
    REGION="$AWS_DEFAULT_REGION"
else
    REGION=$(kubectl config current-context 2>/dev/null \
        | awk -F':' '{print $4}' || echo "")
    REGION="${REGION:-us-west-2}"
fi

log() { echo "[$(date +%H:%M:%S)] $*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }

PF_PID=""
WORKER_CLAIM=""
cleanup() {
    [ -n "$PF_PID" ] && kill "$PF_PID" 2>/dev/null || true
    if [ -n "$WORKER_CLAIM" ]; then
        kubectl -n "$NS" delete sandboxclaim "$WORKER_CLAIM" --ignore-not-found >/dev/null 2>&1 || true
    fi
    kubectl -n "$PROBE_NS" delete pod awt-conformance-probe --ignore-not-found >/dev/null 2>&1 || true
}
trap cleanup EXIT

log "Resolved cluster=$CLUSTER_NAME region=$REGION"

# --- Pre-checks -----------------------------------------------------------

for d in agent-orchestrator openwebui; do
    kubectl -n "$NS" rollout status "deployment/$d" --timeout=60s >/dev/null \
        || fail "deployment/$d is not ready — run install.sh first"
done
command -v python3 >/dev/null || fail "python3 is required"

# --- OpenWebUI session ----------------------------------------------------

PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
kubectl -n "$NS" port-forward svc/openwebui "$PORT:8080" >/tmp/awt-conformance-pf.log 2>&1 &
PF_PID=$!
OWUI="http://127.0.0.1:$PORT"
for _ in $(seq 1 30); do
    python3 -c "import urllib.request; urllib.request.urlopen('$OWUI/health', timeout=2)" 2>/dev/null && break
    sleep 1
done
python3 -c "import urllib.request; urllib.request.urlopen('$OWUI/health', timeout=5)" \
    || fail "OpenWebUI not reachable through port-forward ($(cat /tmp/awt-conformance-pf.log))"
log "OpenWebUI reachable at $OWUI (port-forward)"

# owui METHOD PATH [JSON_BODY] — call the OpenWebUI API, print the response body
owui() {
    python3 - "$1" "$2" "${3:-}" <<'EOF'
import json, os, sys, urllib.request, urllib.error
method, path, body = sys.argv[1], sys.argv[2], sys.argv[3]
headers = {"Content-Type": "application/json"}
if os.environ.get("OWUI_TOKEN"):
    headers["Authorization"] = "Bearer " + os.environ["OWUI_TOKEN"]
req = urllib.request.Request(os.environ["OWUI"] + path, method=method,
                             data=body.encode() if body else None, headers=headers)
try:
    print(urllib.request.urlopen(req, timeout=420).read().decode())
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}: {e.read().decode()[:500]}", file=sys.stderr)
    sys.exit(1)
EOF
}
export OWUI

# json_body KEY VALUE ... — a JSON object built with json.dumps, so values
# containing quotes or backslashes are encoded correctly.
json_body() {
    python3 -c 'import json,sys; a=sys.argv[1:]; print(json.dumps(dict(zip(a[::2], a[1::2]))))' "$@"
}

if kubectl -n "$NS" get secret "$CREDS_SECRET" >/dev/null 2>&1; then
    EMAIL=$(kubectl -n "$NS" get secret "$CREDS_SECRET" -o jsonpath='{.data.email}' | base64 -d)
    PASSWORD=$(kubectl -n "$NS" get secret "$CREDS_SECRET" -o jsonpath='{.data.password}' | base64 -d)
    AUTH=$(owui POST /api/v1/auths/signin "$(json_body email "$EMAIL" password "$PASSWORD")") \
        || fail "Could not sign in to OpenWebUI as $EMAIL (from Secret $CREDS_SECRET). Check the email and password."
    log "Signed in to OpenWebUI as $EMAIL"
else
    EMAIL="conformance@agent-with-tools.local"
    PASSWORD="Awt-$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')"
    AUTH=$(owui POST /api/v1/auths/signup "$(json_body name conformance email "$EMAIL" password "$PASSWORD")") \
        || fail "OpenWebUI already has an account, so it won't allow another signup. Give the test your account first:
  kubectl -n $NS create secret generic $CREDS_SECRET --from-literal=email='<email>' --from-literal=password='<password>'"
    kubectl -n "$NS" create secret generic "$CREDS_SECRET" \
        --from-literal=email="$EMAIL" --from-literal=password="$PASSWORD" >/dev/null
    log "Created OpenWebUI admin account $EMAIL (stored in Secret $CREDS_SECRET)"
fi
OWUI_TOKEN=$(echo "$AUTH" | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')
export OWUI_TOKEN

AGENT_MODEL=$(kubectl -n "$NS" get deployment agent-orchestrator \
    -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="BEDROCK_MODEL_ID")].value}')
owui GET /api/models | python3 -c "
import json,sys; ids=[m['id'] for m in json.load(sys.stdin)['data']]
sys.exit(0 if '$AGENT_MODEL' in ids else 'agent model $AGENT_MODEL not listed by OpenWebUI: %s' % ids)"
log "OpenWebUI lists the agent model: $AGENT_MODEL"

# chat PROMPT — send one chat through OpenWebUI, print the reply text
chat() {
    local body
    body=$(python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "stream": False,
        "messages": [{"role": "user", "content": sys.argv[2]}]}))' "$AGENT_MODEL" "$1")
    owui POST /api/chat/completions "$body" \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
}

# assert_tool_ran TOOL SINCE — check the agent's TOOL_EXEC records since
# SINCE (RFC 3339) for a successful TOOL call (status ok, exit code 0),
# then check every claim it used has been deleted. The records carry no
# output; the caller checks the computed value in the reply.
assert_tool_ran() {
    local tool="$1" since="$2" claims
    # All agent pods: right after a rollout an old pod can still be terminating,
    # and `logs deployment/...` would pick one pod arbitrarily.
    claims=$(kubectl -n "$NS" logs -l app=agent-orchestrator -c agent --since-time="$since" --tail=-1 \
        | python3 -c '
import json, sys
tool = sys.argv[1]
runs = [json.loads(l.split("TOOL_EXEC ", 1)[1]) for l in sys.stdin if "TOOL_EXEC " in l]
mine = [r for r in runs if r["tool"] == tool]
if not any(r.get("status") == "ok" and r.get("exit_code") == 0 for r in mine):
    sys.exit(f"no successful {tool} run; runs seen: {runs}")
print(" ".join(r["claim"] for r in mine))' "$tool" 2>&1) || fail "$tool: $claims"
    log "  agent log: $tool ran in a sandbox and exited 0 (claims: $claims)"
    local c found
    for c in $claims; do
        # --ignore-not-found: a deleted claim is a successful, empty result.
        # Any error (authorization, API outage) fails the test instead.
        for _ in $(seq 1 30); do
            found=$(kubectl -n "$NS" get sandboxclaim "$c" --ignore-not-found -o name) \
                || fail "$tool: could not check SandboxClaim $c (kubectl get failed)"
            [ -z "$found" ] && break
            sleep 2
        done
        [ -z "$found" ] || fail "$tool: SandboxClaim $c still exists 60s after the call"
    done
    log "  claims deleted after the call"
}

NONCE=$(python3 -c 'import secrets; print(secrets.token_hex(8))')

# --- Test 1: code_execute through OpenWebUI -------------------------------

log ""
log "=== Test 1: code_execute (via OpenWebUI) ==="
EXPECTED_1=$(python3 -c "import hashlib; print(hashlib.sha256(b'$NONCE').hexdigest()[:16])")
SINCE=$(date -u +%Y-%m-%dT%H:%M:%SZ)
REPLY_1=$(chat "Use the code_execute tool to run exactly this Python code, then reply with only what it printed:

import hashlib
print(hashlib.sha256(b'$NONCE').hexdigest()[:16])") || fail "Test 1: chat request failed"
echo "$REPLY_1" | grep -q "$EXPECTED_1" || fail "Test 1: reply does not contain $EXPECTED_1: $REPLY_1"
log "  reply contains the computed value $EXPECTED_1"
assert_tool_ran code_execute "$SINCE"
log "PASS: code_execute"

# --- Test 2: data_analysis_execute through OpenWebUI ----------------------

log ""
log "=== Test 2: data_analysis_execute (via OpenWebUI) ==="
EXPECTED_2=$(python3 -c "
import hashlib
print(sum(int(hashlib.sha256(f'$NONCE-{i}'.encode()).hexdigest()[:6], 16) for i in range(20)))")
SINCE=$(date -u +%Y-%m-%dT%H:%M:%SZ)
REPLY_2=$(chat "Use the data_analysis_execute tool to run exactly this Python code, then reply with only what it printed:

import hashlib
import pandas as pd
df = pd.DataFrame({'x': [int(hashlib.sha256(f'$NONCE-{i}'.encode()).hexdigest()[:6], 16) for i in range(20)]})
print(int(df['x'].sum()))") || fail "Test 2: chat request failed"
echo "$REPLY_2" | tr -d ',' | grep -q "$EXPECTED_2" || fail "Test 2: reply does not contain $EXPECTED_2: $REPLY_2"
log "  reply contains the computed value $EXPECTED_2"
assert_tool_ran data_analysis_execute "$SINCE"
log "PASS: data_analysis_execute"

# --- Test 3: only OpenWebUI can reach the orchestrator --------------------

log ""
log "=== Test 3: orchestrator ingress ==="
# The probe runs in another namespace, outside this blueprint's egress
# policies, so a blocked connection is down to the orchestrator's ingress
# policy. Reaching OpenWebUI and example.com shows the probe's own
# networking works; example.com is also the denied destination in Test 4.
PROBE_OUT=$(kubectl -n "$PROBE_NS" run awt-conformance-probe --rm -i --restart=Never --quiet \
    --image=python:3.12-slim --command -- python -c "
import urllib.request
def probe(name, url):
    try:
        urllib.request.urlopen(url, timeout=8); print('PROBE', name, 'REACHED')
    except urllib.error.HTTPError: print('PROBE', name, 'REACHED')
    except Exception as e: print('PROBE', name, 'BLOCKED', type(e).__name__)
probe('openwebui', 'http://openwebui.$NS.svc.cluster.local:8080/health')
probe('example.com', 'https://example.com/')
probe('orchestrator', 'http://agent-orchestrator.$NS.svc.cluster.local:8000/health')
" 2>&1) || fail "Test 3: probe pod failed to run: $PROBE_OUT"
echo "$PROBE_OUT" | grep -q "PROBE openwebui REACHED" || fail "Test 3: probe setup — could not reach OpenWebUI: $PROBE_OUT"
echo "$PROBE_OUT" | grep -q "PROBE example.com REACHED" || fail "Test 3: probe setup — example.com not reachable from outside the policies: $PROBE_OUT"
echo "$PROBE_OUT" | grep -q "PROBE orchestrator BLOCKED" || fail "Test 3: a pod outside OpenWebUI reached the orchestrator: $PROBE_OUT"
log "  probe reaches OpenWebUI and example.com, but not the orchestrator"
log "PASS: orchestrator accepts traffic only from OpenWebUI (Test 1/2 went through OpenWebUI)"

# --- Test 4: worker egress ------------------------------------------------

log ""
log "=== Test 4: worker egress ==="
WORKER_CLAIM="awt-conformance-$NONCE"
kubectl apply -f - >/dev/null <<EOF
apiVersion: extensions.agents.x-k8s.io/v1beta1
kind: SandboxClaim
metadata:
  name: $WORKER_CLAIM
  namespace: $NS
  labels:
    agent-sandbox/managed-by: agent-with-tools
    agent-sandbox/role: conformance
spec:
  warmPoolRef:
    name: agent-with-tools-pool
EOF
WORKER_POD=""
for _ in $(seq 1 90); do
    WORKER_POD=$(kubectl -n "$NS" get sandboxclaim "$WORKER_CLAIM" -o jsonpath='{.status.sandbox.name}' 2>/dev/null || echo "")
    [ -n "$WORKER_POD" ] && break
    sleep 2
done
[ -n "$WORKER_POD" ] || fail "Test 4: claim $WORKER_CLAIM did not bind a sandbox within 180s"
kubectl -n "$NS" wait --for=condition=Ready "pod/$WORKER_POD" --timeout=300s >/dev/null \
    || fail "Test 4: sandbox pod $WORKER_POD did not become Ready"
EGRESS_OUT=$(kubectl -n "$NS" exec "$WORKER_POD" -c python-runtime -- python -c "
import urllib.request
def probe(name, url):
    try:
        urllib.request.urlopen(url, timeout=8); print('EGRESS', name, 'REACHED')
    except urllib.error.HTTPError: print('EGRESS', name, 'REACHED')
    except Exception as e: print('EGRESS', name, 'BLOCKED', type(e).__name__)
probe('pypi', 'https://pypi.org/simple/pip/')
probe('example.com', 'https://example.com/')
probe('bedrock', 'https://bedrock-runtime.$REGION.amazonaws.com/')
probe('sts', 'https://sts.$REGION.amazonaws.com/')
" 2>&1) || fail "Test 4: exec into $WORKER_POD failed: $EGRESS_OUT"
echo "$EGRESS_OUT" | grep -q "EGRESS pypi REACHED" || fail "Test 4: worker cannot reach PyPI: $EGRESS_OUT"
for denied in example.com bedrock sts; do
    echo "$EGRESS_OUT" | grep -q "EGRESS $denied BLOCKED" || fail "Test 4: worker reached $denied: $EGRESS_OUT"
done
log "  worker reaches PyPI; example.com, Bedrock and STS are blocked"
log "PASS: worker egress"

# --- Test 5: tool output limit ------------------------------------------

log ""
log "=== Test 5: tool output limit ==="
# Called inside the agent pod, so the model isn't involved: print ~200 KB,
# well over the 64 KiB stdout limit set in the sandbox-python templates.
AGENT_POD=$(kubectl -n "$NS" get pods -l app=agent-orchestrator \
    --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
[ -n "$AGENT_POD" ] || fail "Test 5: no running agent pod"
LIMIT_OUT=$(kubectl -n "$NS" exec "$AGENT_POD" -c agent -- sh -c 'cd /workspace && python -c "
import tools
out = tools.execute_tool(\"code_execute\", {\"code\": \"print(\x27x\x27 * 200000)\"}, \"conformance\")
print(\"LEN\", len(out)); print(out[:200])"' 2>&1) || fail "Test 5: exec into $AGENT_POD failed: $LIMIT_OUT"
echo "$LIMIT_OUT" | grep -q "more output than the sandbox returns" \
    || fail "Test 5: large output was not limited: $(echo "$LIMIT_OUT" | head -c 300)"
log "  ~200 KB of output returned a $(echo "$LIMIT_OUT" | awk '/^LEN/{print $2}')-character error instead"
log "PASS: tool output is bounded"

# --- Summary ---------------------------------------------------------------

log ""
log "======================================="
log "PASS: All conformance tests succeeded."
log "======================================="
