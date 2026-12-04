#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: bash setup-cluster.sh [--pinned] [new-directory]\n'
  printf 'Fetch the latest AI on EKS base from GitHub without running Terraform.\n'
  printf 'Use --pinned to fetch the commit used by the Cluster Builder instead.\n'
}

builder_revision='__BUILDER_REVISION__'
ref=refs/heads/main
case "${1:-}" in
  --pinned) ref="$builder_revision"; shift ;;
  -h|--help) usage; exit 0 ;;
esac
if [[ $# -gt 1 || "${1:-}" == -* ]]; then
  usage >&2
  exit 2
fi

target="${1:-./ai-on-eks-cluster}"
if [[ -e "$target" || -L "$target" ]]; then
  printf 'Destination already exists: %s\n' "$target" >&2
  exit 1
fi

if ! command -v git >/dev/null; then
  printf 'Git with sparse-checkout support is required.\n' >&2
  exit 1
fi

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
checkout="$scratch/checkout"
git init --quiet "$checkout"
git -C "$checkout" remote add origin https://github.com/awslabs/ai-on-eks.git
git -C "$checkout" config remote.origin.promisor true
git -C "$checkout" config remote.origin.partialclonefilter blob:none
git -C "$checkout" sparse-checkout set --cone infra/base/terraform
printf 'Fetching %s from awslabs/ai-on-eks on GitHub...\n' "$ref"
git -C "$checkout" fetch --quiet --depth=1 --filter=blob:none origin "$ref"
git -C "$checkout" checkout --quiet --detach FETCH_HEAD
revision=$(git -C "$checkout" rev-parse HEAD)
base="$checkout/infra/base/terraform"
if [[ ! -f "$base/variables.tf" || ! -f "$base/deploy.sh" ]]; then
  printf 'The fetched revision does not contain the expected Terraform base.\n' >&2
  exit 1
fi

# Deploy and cleanup scripts read ../blueprint.tfvars from inside _LOCAL.
mkdir -- "$target"
mkdir -p -- "$target/terraform/_LOCAL"
cp -R -- "$base/." "$target/terraform/_LOCAL/"
cp -- "$checkout/LICENSE" "$checkout/NOTICE" "$target/"
printf '%s\n' "$revision" > "$target/SOURCE_REVISION"
cat > "$target/terraform/blueprint.tfvars" <<'__BLUEPRINT_END__'
__BLUEPRINT_CONTENT__
__BLUEPRINT_END__

printf '\nPrepared %s using GitHub revision %s.\n' "$target" "$revision"
if [[ "$revision" != "$builder_revision" ]]; then
  printf 'The inputs were generated against %s. Review variables.tf for changes, or use --pinned in a new directory.\n' "$builder_revision"
fi
printf 'No AWS resources were created. With Terraform, AWS CLI credentials, and jq ready:\n'
printf '  cd %q\n' "$target/terraform/_LOCAL"
printf '  bash deploy.sh bootstrap    # creates the S3 state bucket if needed\n'
printf '  bash deploy.sh init        # downloads Terraform providers and remote modules\n'
printf '  bash deploy.sh plan        # review changes; a fresh cluster may need staged apply\n'
printf 'After reviewing inputs and AWS prerequisites, run bash deploy.sh apply false to confirm each apply stage.\n'
