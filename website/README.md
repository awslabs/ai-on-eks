# Website

This website is built using [Docusaurus 2](https://docusaurus.io/), a modern static website generator.

### Installation

Use a Git checkout with Node.js 20+ and Go 1.23+. The Cluster Builder catalog is generated during the Docusaurus build and local preview.

```
$ npm install
```

### Local Development

```
$ npm run start
```

This command starts a local development server and opens up a browser window. Most changes are reflected live without having to restart the server.

### Cluster Builder

Open `/ai-on-eks/cluster-builder` to select a preset and edit Terraform inputs. **Download setup script** saves `setup-cluster.sh` with those inputs embedded. Run it with Bash and Git 2.25+ from any directory:

```bash
bash setup-cluster.sh ./my-cluster
```

The script fetches `main` from `awslabs/ai-on-eks` using a shallow sparse checkout. It copies the shared Terraform root, local modules, manifests, templates, and existing deployment scripts into `my-cluster/terraform/_LOCAL`, writes `my-cluster/terraform/blueprint.tfvars`, and records the downloaded commit in `my-cluster/SOURCE_REVISION`. It refuses to overwrite an existing directory and does not contact AWS. To fetch the exact revision used by the builder instead, run `bash setup-cluster.sh --pinned ./my-cluster` with a new destination.

Pinned setup requires that the revision be available in the upstream GitHub repository. For local or fork-only commits, use the default `main` fetch or use the standalone `blueprint.tfvars` with your own checkout.

Review the generated inputs, AWS quotas, and network access. Set secrets locally through Terraform inputs or environment variables. With Terraform, AWS CLI credentials, and jq available, use the existing deployment workflow:

```bash
cd my-cluster/terraform/_LOCAL
bash deploy.sh bootstrap  # Create the S3 state bucket if needed
bash deploy.sh init       # Fetch external Terraform modules and providers
bash deploy.sh plan
```

A fresh cluster may need the staged apply before a full plan can resolve Kubernetes providers. Use `bash deploy.sh apply false` only when ready to review and approve the stages. To work in an existing checkout instead, download just `blueprint.tfvars` and save it to `infra/custom/terraform/blueprint.tfvars` at the revision printed in the file.

#### Updating a deployed cluster

Select **Update an existing cluster** and import the exact `blueprint.tfvars` used by that deployment. The browser parses native HCL locally and preserves the original text outside edited expressions. It never uploads input files. Unknown, sensitive, and non-literal assignments remain untouched; an export can therefore still contain secrets from the imported file. Use **Deployed variables.tf** from the running stack for omitted input defaults, or explicitly confirm that the revision stamped on the file is the revision actually deployed and matches the site. Do not infer the deployed revision from a cluster name or from a builder-generated comment.

**Add-ons only** permits enabling recognized workload and EKS add-ons and configuring their required ingress inputs without resetting the original blueprint or replacing its existing add-on entries. Review the diff and download `blueprint.updated.tfvars`. From the already initialized Terraform root, using the same code, backend, workspace, credentials, and other inputs, run the downloaded guard:

```bash
bash /path/to/guard-addon-plan.sh -- reviewed.tfplan -var-file=../blueprint.updated.tfvars
terraform show reviewed.tfplan
# Only after reviewing the full saved plan:
terraform apply reviewed.tfplan
```

Pass any other `-var-file` arguments in their original order, substituting the updated file at the original file’s position. Preserve `TF_VAR_*` and auto-loaded inputs; the site cannot see those or confirm which settings were last applied. The guard requires Terraform 1.11+ and jq, uses existing cluster identity outputs, blocks incomplete plans, moves/imports, deletions, and replacements, and lists in-place updates. It does not guarantee that an in-place update is harmless or that a supplied state belongs to the intended cluster. Saved plans may contain secrets. If this is the intended change, promote the updated input file into your deployment’s source of truth after apply so the next plan does not undo the addition.

`scripts/cluster-catalog` uses HashiCorp HCL to read Git-tracked `infra/base/terraform/*.tf` and literal `blueprint.tfvars` assignments from compatible stack folders. Modules are listed as source references; variable declarations—not comments or folder names—drive the controls. Presets with undeclared inputs, stack-specific Terraform, or extra files copied by their installer are excluded. Each site build regenerates the catalog from the checkout; browser edits never call GitHub or require a GitHub token.

### Build

```
$ npm run build
```

This command generates static content into the `build` directory and can be served using any static contents hosting service.

### Testing your Build Locally
It is important to test your build locally before deploying it. Docusaurus provides a docusaurus serve command for that:

```
$ npm run serve
```

By default, this will load your site at http://localhost:3000/.

### Deployment

Deployment of this site is done through GitHub workflows.
