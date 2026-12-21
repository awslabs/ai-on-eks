#!/bin/bash
# Agent-with-Tools blueprint — mode-aware install.
#
# Deploys the "sandbox as a tool" workload on top of the agent-sandbox
# platform:
#   - The base blueprint's shared Python SandboxTemplate
#     (../manifests/sandbox-python-<tier>.yaml), its ingress policy and
#     sandboxd auth Secret, and one warm pool for both tools
#   - A Bedrock IAM role for the agent (unless you supply one)
#   - Agent orchestrator (unsandboxed; reached only from OpenWebUI)
#   - OpenWebUI (unsandboxed, user-facing chat UI)
#   - Egress policies (mode-aware: Cilium on Standard EKS, ANP on Auto Mode)
#
# Prerequisites (checked before anything is installed):
#   - infra/agent-sandbox deployed, with its platform manifests applied
#     (namespace; on Standard EKS also the gVisor RuntimeClass + NodePool).
#     See infra/agent-sandbox/README.md, "Apply the Platform Manifests".
#   - The egress example applied: cd ../egress && ./install.sh
#   - kubectl configured against the cluster
#
# Usage:
#   cd blueprints/agent-sandbox/agent-with-tools
#   ./install.sh                    # Full deploy
#   ./install.sh uninstall          # Remove all blueprint resources
#
# Environment:
#   BEDROCK_MODEL_ID  Bedrock model or inference profile (default below)
#   AGENT_ROLE_ARN    Use this existing IAM role for the agent instead of
#                     creating one. It must trust
#                     system:serviceaccount:agent-sandboxes:agent-orchestrator-sa
#                     and allow bedrock:InvokeModel. It is never modified.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
INFRA_DIR="$(cd "$SCRIPT_DIR/../../../infra/agent-sandbox" && pwd)"
MANIFEST_DIR="$SCRIPT_DIR/manifests"
# Shared pieces from the base agent-sandbox blueprint: the Python
# SandboxTemplate, the Bedrock permission template, and the egress
# example's opt-in allowlists.
BASE_MANIFEST_DIR="$(cd "$SCRIPT_DIR/../manifests" && pwd)"
BASE_ALLOWLIST_DIR="$(cd "$SCRIPT_DIR/../egress/manifests/allowlists" && pwd)"
AGENT_DIR="$SCRIPT_DIR/agent"
NS="agent-sandboxes"
PHASE="${1:-install}"

PLATFORM_DOCS="infra/agent-sandbox/README.md#apply-the-platform-manifests"
EGRESS_DOCS="blueprints/agent-sandbox/egress/README.md"

# Configurable defaults
BEDROCK_MODEL_ID="${BEDROCK_MODEL_ID:-us.anthropic.claude-sonnet-4-6}"

# Region precedence (matches sibling blueprints):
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
CLUSTER_NAME="${CLUSTER_NAME:-agent-sandbox}"

# IAM role this blueprint creates for the agent when AGENT_ROLE_ARN is
# unset. IAM role names are account-wide but cluster names are only
# unique per region, so the name includes the region, and the role is
# tagged with the owning cluster's ARN. install and uninstall only change
# or delete a role whose tag matches this cluster.
AGENT_ROLE_NAME="${CLUSTER_NAME}-${REGION}-agent-with-tools"
ROLE_TAG_KEY="agent-sandbox/cluster-arn"
[ -n "${AGENT_ROLE_ARN:-}" ] || [ "${#AGENT_ROLE_NAME}" -le 64 ] || {
    echo "FAIL: generated IAM role name '$AGENT_ROLE_NAME' is longer than 64 characters; set AGENT_ROLE_ARN to an existing role." >&2
    exit 1
}

log() { echo "[$(date +%H:%M:%S)] $*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }

detect_compute_mode() {
    local enabled attempt
    for attempt in 1 2 3; do
        enabled=$(aws eks describe-cluster --name "$CLUSTER_NAME" --region "$REGION" \
            --query 'cluster.computeConfig.enabled' --output text 2>/dev/null || echo "")
        if [ "$enabled" = "True" ] || [ "$enabled" = "true" ]; then
            COMPUTE_MODE="automode"
            SANDBOX_TIER="runc"
            log "Detected EKS Auto Mode — using runc tier for sandboxes."
            return 0
        fi
        if [ "$enabled" = "False" ] || [ "$enabled" = "false" ]; then
            COMPUTE_MODE="standard"
            SANDBOX_TIER="gvisor"
            log "Detected Standard EKS — using gVisor tier for sandboxes."
            return 0
        fi
        if [ "$attempt" -lt 3 ]; then sleep 2; fi
    done
    fail "Could not determine compute mode for cluster $CLUSTER_NAME in $REGION."
}

require_prereqs() {
    log "Checking prerequisites..."
    [[ "$REGION" =~ ^[a-z]{2}(-[a-z]+)+-[0-9]+$ ]] || fail "Not an AWS region: $REGION"
    kubectl cluster-info >/dev/null 2>&1 \
        || fail "kubectl cannot reach the cluster"
    kubectl get deployment -n agent-sandbox-system agent-sandbox-controller >/dev/null 2>&1 \
        || fail "agent-sandbox controller missing — deploy infra/agent-sandbox first (infra/agent-sandbox/install.sh)."
    kubectl get crd sandboxwarmpools.extensions.agents.x-k8s.io >/dev/null 2>&1 \
        || fail "agent-sandbox CRDs missing — the controller install did not complete."
    kubectl get ns "$NS" >/dev/null 2>&1 \
        || fail "Namespace $NS missing — apply the platform manifests first. See $PLATFORM_DOCS."

    if [ "$COMPUTE_MODE" = "standard" ]; then
        kubectl get runtimeclass gvisor >/dev/null 2>&1 \
            || fail "RuntimeClass gvisor missing — apply runtimeclass-gvisor.yaml. See $PLATFORM_DOCS."
        kubectl get nodepool agent-sandbox-gvisor >/dev/null 2>&1 \
            || fail "NodePool agent-sandbox-gvisor missing — apply karpenter-nodepool-gvisor.yaml. See $PLATFORM_DOCS."
        kubectl get ciliumclusterwidenetworkpolicy admin-block-imds >/dev/null 2>&1 \
            || fail "Egress example not applied (CiliumClusterwideNetworkPolicy admin-block-imds missing). See $EGRESS_DOCS."
    else
        local npc
        npc=$(kubectl -n kube-system get configmap amazon-vpc-cni \
            -o jsonpath='{.data.enable-network-policy-controller}' 2>/dev/null || echo "")
        [ "$npc" = "true" ] \
            || fail "Network Policy Controller not enabled — apply the egress example. See $EGRESS_DOCS."
    fi
}

ensure_agent_role() {
    # The agent gets its own Bedrock role so this blueprint never edits
    # the egress example's shared role. A caller-supplied role is used
    # as-is.
    if [ -n "${AGENT_ROLE_ARN:-}" ]; then
        log "Using caller-supplied agent role: $AGENT_ROLE_ARN (not modified)."
        return 0
    fi
    local account_id oidc_id trust perms
    account_id=$(aws sts get-caller-identity --query Account --output text)
    oidc_id=$(aws eks describe-cluster --name "$CLUSTER_NAME" --region "$REGION" \
        --query 'cluster.identity.oidc.issuer' --output text | awk -F'/' '{print $NF}')
    local issuer="oidc.eks.${REGION}.amazonaws.com/id/${oidc_id}"
    aws iam get-open-id-connect-provider \
        --open-id-connect-provider-arn "arn:aws:iam::${account_id}:oidc-provider/${issuer}" >/dev/null 2>&1 \
        || fail "IAM OIDC provider for the cluster is missing — the infra/agent-sandbox install creates it."

    local cluster_arn
    cluster_arn=$(aws eks describe-cluster --name "$CLUSTER_NAME" --region "$REGION" \
        --query 'cluster.arn' --output text)

    trust=$(mktemp -t awt-trust.XXXXXX.json)
    perms=$(mktemp -t awt-perms.XXXXXX.json)
    # Clear the trap as it fires, so it doesn't run on later returns.
    trap 'rm -f "$trust" "$perms"; trap - RETURN' RETURN
    cat > "$trust" <<EOF
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Federated": "arn:aws:iam::${account_id}:oidc-provider/${issuer}"},
    "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {"StringEquals": {
      "${issuer}:sub": "system:serviceaccount:${NS}:agent-orchestrator-sa",
      "${issuer}:aud": "sts.amazonaws.com"
    }}
  }]
}
EOF
    jq 'del(.Comment)' "$BASE_MANIFEST_DIR/iam/bedrock-permissions.template.json" \
        | sed -e "s|<ACCOUNT_ID>|$account_id|g" > "$perms"

    if aws iam get-role --role-name "$AGENT_ROLE_NAME" >/dev/null 2>&1; then
        local owner
        owner=$(role_owner)
        [ "$owner" = "$cluster_arn" ] \
            || fail "IAM role $AGENT_ROLE_NAME exists but belongs to ${owner:-no cluster} (expected $cluster_arn). Set AGENT_ROLE_ARN to use a role of your own."
        log "Updating agent IAM role $AGENT_ROLE_NAME (trust follows the current OIDC provider)..."
        aws iam update-assume-role-policy --role-name "$AGENT_ROLE_NAME" \
            --policy-document "file://$trust" >/dev/null
    else
        log "Creating agent IAM role $AGENT_ROLE_NAME..."
        aws iam create-role --role-name "$AGENT_ROLE_NAME" \
            --assume-role-policy-document "file://$trust" \
            --description "agent-with-tools orchestrator - Bedrock invoke (IRSA)" \
            --tags "Key=$ROLE_TAG_KEY,Value=$cluster_arn" >/dev/null
    fi
    aws iam put-role-policy --role-name "$AGENT_ROLE_NAME" \
        --policy-name BedrockInvoke --policy-document "file://$perms"
    AGENT_ROLE_ARN="arn:aws:iam::${account_id}:role/${AGENT_ROLE_NAME}"
}

role_owner() {
    # Cluster ARN the agent role is tagged with (empty if untagged).
    aws iam list-role-tags --role-name "$AGENT_ROLE_NAME" \
        --query "Tags[?Key=='$ROLE_TAG_KEY'].Value" --output text 2>/dev/null || echo ""
}

delete_agent_role() {
    if [ -n "${AGENT_ROLE_ARN:-}" ]; then
        log "Leaving caller-supplied role $AGENT_ROLE_ARN in place."
        return 0
    fi
    if ! aws iam get-role --role-name "$AGENT_ROLE_NAME" >/dev/null 2>&1; then
        return 0
    fi
    local cluster_arn owner
    cluster_arn=$(aws eks describe-cluster --name "$CLUSTER_NAME" --region "$REGION" \
        --query 'cluster.arn' --output text 2>/dev/null || echo "")
    owner=$(role_owner)
    if [ -z "$cluster_arn" ] || [ "$owner" != "$cluster_arn" ]; then
        log "Leaving IAM role $AGENT_ROLE_NAME in place (tagged for ${owner:-no cluster}, not ${cluster_arn:-this cluster})."
        return 0
    fi
    log "Deleting agent IAM role $AGENT_ROLE_NAME..."
    aws iam delete-role-policy --role-name "$AGENT_ROLE_NAME" --policy-name BedrockInvoke 2>/dev/null || true
    aws iam delete-role --role-name "$AGENT_ROLE_NAME"
}

ensure_sandbox_auth_secret() {
    # sandboxd in each sandbox-python pod requires a bearer token. The
    # pods get only its SHA-256 digest; the agent gets the token. Keep an
    # existing Secret: running sandboxes were started with its digest.
    if kubectl -n "$NS" get secret sandbox-python-auth >/dev/null 2>&1; then
        log "sandbox-python-auth Secret already exists — keeping it."
        return 0
    fi
    log "Creating sandbox-python-auth Secret (sandboxd bearer token)..."
    local token digest
    token=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
    digest=$(printf %s "$token" | python3 -c 'import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())')
    kubectl -n "$NS" create secret generic sandbox-python-auth \
        --from-literal=token="$token" \
        --from-literal=token-sha256="$digest" >/dev/null
}

render() {
    # Render a manifest's cluster-specific placeholders.
    #   __REGION__              configured AWS region (Bedrock + STS hostnames)
    #   __TIER__                sandbox runtime tier (runc | gvisor)
    #   __COREDNS_IP__          CoreDNS address (.10 of the Service CIDR)
    #   __KUBERNETES_SVC_IP__   Kubernetes API Service address (.1)
    local cidr coredns_ip api_ip
    cidr=$(aws eks describe-cluster --name "$CLUSTER_NAME" --region "$REGION" \
        --query 'cluster.kubernetesNetworkConfig.serviceIpv4Cidr' --output text)
    coredns_ip=$(python3 -c "import ipaddress,sys; print(ipaddress.ip_network(sys.argv[1])[10])" "$cidr")
    api_ip=$(python3 -c "import ipaddress,sys; print(ipaddress.ip_network(sys.argv[1])[1])" "$cidr")
    sed -e "s|__REGION__|$REGION|g" \
        -e "s|__TIER__|${SANDBOX_TIER:-runc}|g" \
        -e "s|__COREDNS_IP__|$coredns_ip|g" \
        -e "s|__KUBERNETES_SVC_IP__|$api_ip|g" \
        "$1"
}

apply_network_policies() {
    log "Applying network policies ($COMPUTE_MODE mode)..."
    # Ingress: only OpenWebUI may call the orchestrator, and only the
    # orchestrator may reach sandboxd. Standard NetworkPolicies, enforced
    # by Cilium and by the Auto Mode network policy controller.
    kubectl apply -f "$MANIFEST_DIR/agent-ingress.yaml"
    kubectl apply -f "$BASE_MANIFEST_DIR/sandbox-python-ingress.yaml"

    # Egress. Sandboxes use the base egress example's package-registries
    # allowlist (the sandbox-python template labels its pods
    # `allowlist: package-registries`).
    if [ "$COMPUTE_MODE" = "automode" ]; then
        render "$MANIFEST_DIR/egress/anp-agent-allowlist.yaml" | kubectl apply -f -
        render "$MANIFEST_DIR/egress/anp-openwebui-allowlist.yaml" | kubectl apply -f -
        # The package-registries ANP has no DNS rule; sandboxes need one.
        render "$MANIFEST_DIR/egress/anp-sandbox-dns.yaml" | kubectl apply -f -
        kubectl apply -f "$BASE_ALLOWLIST_DIR/anp/package-registries.yaml"
    else
        render "$MANIFEST_DIR/egress/cilium-agent-allowlist.yaml" | kubectl apply -f -
        kubectl apply -f "$MANIFEST_DIR/egress/cilium-openwebui-allowlist.yaml"
        kubectl apply -f "$BASE_ALLOWLIST_DIR/cilium/package-registries.yaml"
    fi
}

apply_sandbox_templates() {
    ensure_sandbox_auth_secret
    log "Applying shared sandbox-python template + warm pool (tier: $SANDBOX_TIER)..."
    kubectl apply -f "$BASE_MANIFEST_DIR/sandbox-python-${SANDBOX_TIER}.yaml"
    render "$MANIFEST_DIR/sandbox-warm-pools.yaml" | kubectl apply -f -
}

wait_for_worker() {
    # A tool call needs a ready sandbox. Wait until the warm pool reports at
    # least one, so a broken runtime (e.g. gVisor bootstrap) or a failed
    # package install fails the install instead of every tool call.
    local pool=agent-with-tools-pool ready="" i
    log "Waiting for a ready sandbox in $pool (up to 10 min — the first one may need a new node)..."
    for i in $(seq 1 60); do
        ready=$(kubectl -n "$NS" get sandboxwarmpool "$pool" -o jsonpath='{.status.readyReplicas}' 2>/dev/null || echo "")
        if [ -n "$ready" ] && [ "$ready" -ge 1 ]; then
            log "Warm pool $pool has $ready ready sandbox(es)."
            return 0
        fi
        sleep 10
    done
    echo "" >&2
    echo "Diagnostics for warm pool $pool:" >&2
    kubectl -n "$NS" get sandboxwarmpool "$pool" -o wide >&2 || true
    local pods p c
    pods=$(kubectl -n "$NS" get pods -l agent-sandbox/role=python -o name 2>/dev/null || echo "")
    kubectl -n "$NS" get pods -l agent-sandbox/role=python -o wide >&2 || true
    for p in $pods; do
        echo "--- events for $p" >&2
        kubectl -n "$NS" get events --field-selector "involvedObject.name=${p#pod/}" \
            --sort-by=.lastTimestamp 2>/dev/null | tail -10 >&2 || true
        for c in install-sandboxd install-python-packages python-runtime; do
            echo "--- logs $p -c $c" >&2
            kubectl -n "$NS" logs "$p" -c "$c" --tail=20 >&2 2>/dev/null || true
        done
    done
    fail "warm pool $pool has no ready sandbox after 10 minutes, so tool calls can't run."
}

rollout_or_fail() {
    # $1 = deployment, $2 = container for logs
    local deploy="$1" container="$2"
    if ! kubectl -n "$NS" rollout status "deployment/$deploy" --timeout=300s; then
        echo "" >&2
        echo "Diagnostics for deployment/$deploy:" >&2
        kubectl -n "$NS" get pods -l "app=$deploy" -o wide >&2 || true
        kubectl -n "$NS" describe pods -l "app=$deploy" 2>/dev/null | tail -25 >&2 || true
        kubectl -n "$NS" logs "deployment/$deploy" -c "$container" --tail=40 >&2 || true
        fail "deployment/$deploy did not become ready within 5 minutes."
    fi
}

deploy_agent() {
    log "Deploying agent-orchestrator (model: $BEDROCK_MODEL_ID, region: $REGION)..."

    # Apply the deployment manifest first (creates SA, Role, RoleBinding, Service)
    sed -e "s|__AWS_REGION__|$REGION|g" \
        -e "s|__BEDROCK_MODEL_ID__|$BEDROCK_MODEL_ID|g" \
        "$MANIFEST_DIR/agent-deployment.yaml" \
        | kubectl apply -f -

    # Overwrite the ConfigMap with real code (the manifest creates a placeholder;
    # this ensures the real files take precedence regardless of apply order)
    log "Injecting agent code into ConfigMap..."
    kubectl -n "$NS" create configmap agent-server-code \
        --from-file=agent_server.py="$AGENT_DIR/agent_server.py" \
        --from-file=tools.py="$AGENT_DIR/tools.py" \
        --from-file=requirements.txt="$AGENT_DIR/requirements.txt" \
        --dry-run=client -o yaml | kubectl apply -f -

    # IRSA: bind the ServiceAccount to the agent's Bedrock role
    kubectl annotate serviceaccount agent-orchestrator-sa -n "$NS" \
        "eks.amazonaws.com/role-arn=$AGENT_ROLE_ARN" \
        --overwrite

    # Restart the deployment so it picks up the real ConfigMap contents
    kubectl -n "$NS" rollout restart deployment/agent-orchestrator

    log "Waiting for agent-orchestrator to be ready (up to 5 min)..."
    rollout_or_fail agent-orchestrator agent
}

deploy_openwebui() {
    log "Deploying OpenWebUI..."
    kubectl apply -f "$MANIFEST_DIR/openwebui-deployment.yaml"
    log "Waiting for OpenWebUI to be ready (up to 5 min)..."
    rollout_or_fail openwebui openwebui
}

print_success() {
    echo ""
    log "=== Installation complete ==="
    echo ""
    echo "Compute mode:    $COMPUTE_MODE"
    echo "Sandbox tier:    $SANDBOX_TIER"
    echo "Bedrock model:   $BEDROCK_MODEL_ID"
    echo "Bedrock region:  $REGION"
    echo "Agent IAM role:  $AGENT_ROLE_ARN"
    echo ""
    echo "Open the chat UI (ClusterIP — reach it via a local port-forward):"
    echo "  kubectl -n $NS port-forward svc/openwebui 8080:8080"
    echo "  Then open http://localhost:8080 and create the admin account."
    echo ""
    echo "Run the conformance test (drives the same OpenWebUI path):"
    echo "  ./conformance.sh"
}

uninstall() {
    log "Uninstalling agent-with-tools blueprint..."

    # Deployments, services, RBAC, config
    kubectl -n "$NS" delete deployment agent-orchestrator openwebui --ignore-not-found
    kubectl -n "$NS" delete service agent-orchestrator openwebui --ignore-not-found
    kubectl -n "$NS" delete pvc openwebui-data --ignore-not-found
    kubectl -n "$NS" delete configmap agent-server-code --ignore-not-found
    kubectl -n "$NS" delete secret agent-with-tools-conformance --ignore-not-found
    kubectl -n "$NS" delete serviceaccount agent-orchestrator-sa --ignore-not-found
    kubectl -n "$NS" delete role agent-orchestrator-role --ignore-not-found
    kubectl -n "$NS" delete rolebinding agent-orchestrator-binding --ignore-not-found

    # Warm pool and any claims still held by the agent
    kubectl -n "$NS" delete sandboxwarmpool agent-with-tools-pool --ignore-not-found
    kubectl -n "$NS" delete sandboxclaims -l agent-sandbox/managed-by=agent-with-tools --ignore-not-found

    # This blueprint's network policies (both backends; missing CRDs are fine)
    kubectl -n "$NS" delete networkpolicy agent-orchestrator-ingress --ignore-not-found
    kubectl -n "$NS" delete ciliumnetworkpolicy agent-orchestrator-allowlist openwebui-allowlist \
        --ignore-not-found 2>/dev/null || true
    kubectl -n "$NS" delete applicationnetworkpolicy agent-orchestrator-allowlist openwebui-allowlist \
        sandbox-python-dns --ignore-not-found 2>/dev/null || true

    delete_agent_role

    # The shared sandbox-python templates, their ingress policy and auth
    # Secret, and the package-registries allowlist belong to the base
    # blueprint and may be used by other workloads, so they are left in place.
    log "Leaving shared sandbox-python templates, ingress policy, auth Secret, and package-registries allowlist in place."
    log "Uninstall complete."
}

case "$PHASE" in
    install)
        detect_compute_mode
        require_prereqs
        ensure_agent_role
        apply_network_policies
        apply_sandbox_templates
        wait_for_worker
        deploy_agent
        deploy_openwebui
        print_success
        ;;
    uninstall)
        uninstall
        ;;
    *)
        echo "Unknown phase: $PHASE" >&2
        echo "Usage: $0 [install|uninstall]" >&2
        exit 1
        ;;
esac
