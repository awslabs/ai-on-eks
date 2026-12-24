#!/usr/bin/env bash
set -euo pipefail
umask 077

usage() {
  printf 'Usage: bash guard-addon-plan.sh -- new-plan-file -var-file=updated.tfvars [...]\n' >&2
  printf 'Run from the existing initialized Terraform root and preserve input-file order.\n' >&2
  exit 2
}

[[ "${1:-}" == -- && $# -ge 3 ]] || usage
shift
output=$1
shift
[[ "$output" != -* && ! -e "$output" && ! -L "$output" ]] || {
  printf 'Choose a plan file that does not already exist.\n' >&2
  exit 1
}
for arg in "$@"; do
  [[ "$arg" == -var-file=?* ]] || usage
done

# Do not allow hidden targeting, refresh, or other plan options to defeat review.
unset TF_CLI_ARGS TF_CLI_ARGS_plan TF_CLI_ARGS_show TF_CLI_ARGS_output
name=$(terraform output -raw deployment_name)
identity=$(terraform output -raw configure_kubectl)
[[ -n "$name" && -n "$identity" ]] || {
  printf 'No existing AI on EKS cluster was found in the selected state.\n' >&2
  exit 1
}
printf 'Planning against workspace %s, deployment %s.\n' "$(terraform workspace show)" "$name"

scratch=$(mktemp -d "$(dirname -- "$output")/.addon-plan.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
terraform plan -input=false -out="$scratch/plan" "$@"
terraform show -json "$scratch/plan" > "$scratch/plan.json"
if ! jq -e --arg deployment "$name" --arg identity "$identity" '
  .errored == false and .complete == true and
  .planned_values.outputs.deployment_name.value == $deployment and
  .planned_values.outputs.configure_kubectl.value == $identity and
  all((.resource_changes // [])[];
    (.previous_address == null) and (.change.importing == null) and
    (.change.actions == ["no-op"] or .change.actions == ["read"] or
     .change.actions == ["create"] or .change.actions == ["update"])) and
  all((.resource_drift // [])[]; (.change.actions | index("delete") | not))
' "$scratch/plan.json" >/dev/null; then
  printf 'Rejected: incomplete plan, changed cluster identity, state moves/imports, or resource deletes/replacements. No plan saved.\n' >&2
  exit 1
fi

printf '\nIn-place updates to review:\n'
jq -r '[.resource_changes[]? | select(.change.actions == ["update"]) | .address] | if length == 0 then "  (none)" else .[] end' "$scratch/plan.json"
ln -- "$scratch/plan" "$output"
printf '\nSaved %s. Review it with terraform show, then apply that exact plan only if all changes are intended:\n' "$output"
printf '  terraform apply %q\n' "$output"
