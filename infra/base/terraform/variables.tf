variable "name" {
  description = "Name of the VPC and EKS Cluster"
  default     = "ai-stack"
  type        = string
}

variable "region" {
  description = "region"
  default     = "us-west-2"
  type        = string
}

variable "eks_cluster_version" {
  description = "EKS Cluster version"
  default     = "1.36"
  type        = string
}

variable "capacity_block_reservation_id" {
  description = "ID of capacity block reservation"
  default     = ""
  type        = string
}

variable "solution_description" {
  description = "Description of the solution"
  default     = null
  type        = string
}

variable "solution_id" {
  description = "ID of the solution"
  default     = null
  type        = string
}

# VPC with configurable AZs - CIDR size should match AZ count
variable "vpc_cidr" {
  description = "VPC CIDR. This should be a valid private (RFC 1918) CIDR range. Recommended to use a /16 CIDR"
  default     = "10.0.0.0/16"
  type        = string
}

variable "availability_zones_count" {
  description = "Number of availability zones to use for the deployment. If region has fewer availability zones than the selected number, the region's max count will be used. "
  type        = number
  default     = 6
  validation {
    condition     = var.availability_zones_count >= 2 && var.availability_zones_count <= 6
    error_message = "The availability_zones_count must be between 2 and 6."
  }
}

variable "local_zones_count" {
  description = "Number of local zones to use for the deployment"
  type        = number
  default     = 0
}

variable "private_subnets_cidr_prefix" {
  description = "CIDR prefix for the private subnets"
  type        = number
  default     = 24
}

variable "public_subnets_cidr_prefix" {
  description = "CIDR prefix for the public subnets"
  type        = number
  default     = 24
}

variable "control_plane_subnets_cidr_prefix" {
  description = "CIDR prefix for the control plane subnets"
  type        = number
  default     = 26
}

variable "single_nat_gateway" {
  description = "Use a single NAT Gateway for all AZs (cost-effective for dev/test). Set to false for production to use one NAT Gateway per AZ for high availability."
  type        = bool
  default     = true
}

# RFC6598 range 100.64.0.0/10
# Note you can only add /16 range to VPC. You can add multiples of /16 if required
variable "secondary_cidr_blocks" {
  description = "Secondary CIDR blocks to be attached to VPC"
  default     = ["100.64.0.0/16", "100.65.0.0/16", "100.66.0.0/16", "100.67.0.0/16"]
  type        = list(string)
}

variable "enable_database_subnets" {
  description = "Whether or not to enable the database subnets"
  type        = bool
  default     = false
}

variable "database_subnets_cidr_prefix" {
  description = "CIDR prefix for the database subnets"
  type        = number
  default     = 24
}

variable "enable_eks_auto_mode" {
  description = "Whether or not to use auto mode for the cluster"
  type        = bool
  default     = false
}

variable "allowed_inbound_cidrs" {
  description = "Comma separated string of allowed inbound CIDRs. Used for ingress deployments to restrict access on the load balancer."
  type        = string
  default     = "203.0.113.10/32"
}

# EKS Addons
variable "enable_cluster_addons" {
  description = <<DESC
A map of EKS addon names to boolean values that control whether each addon is enabled.
This allows fine-grained control over which addons are deployed by this Terraform stack.
To enable or disable an addon, set its value to `true` or `false` in your blueprint.tfvars file.
If you need to add a new addon, update this variable definition and also adjust the logic
in the EKS module (e.g., in eks.tf locals) to include any custom configuration needed.
DESC

  type = map(bool)
  default = {
    coredns                         = true
    kube-proxy                      = true
    vpc-cni                         = true
    eks-pod-identity-agent          = true
    metrics-server                  = true
    eks-node-monitoring-agent       = true
    amazon-cloudwatch-observability = false
  }
}

variable "vpc_cni_configuration" {
  description = "Configuration values for the VPC CNI addon (e.g., ENABLE_PREFIX_DELEGATION, WARM_PREFIX_TARGET). Passed as-is to the addon's configuration_values via jsonencode."
  type        = any
  default     = {}
}

# Infrastructure Variables
variable "bottlerocket_data_disk_snapshot_id" {
  description = "Bottlerocket Data Disk Snapshot ID"
  type        = string
  default     = ""
}
variable "enable_aws_efs_csi_driver" {
  description = "Enable AWS EFS CSI Driver"
  type        = bool
  default     = false
}
variable "enable_aws_efa_k8s_device_plugin" {
  description = "Enable AWS EFA K8s Device Plugin"
  type        = bool
  default     = false
}
variable "efa_network_interfaces_policy" {
  description = "EFA network interfaces policy (1 = IP Optimized, 2 = Bandwidth Optimized)"
  type        = number
  default     = 1
}
variable "aws_efa_k8s_device_plugin_version" {
  description = "AWS EFA K8s Device Plugin chart version"
  type        = string
  default     = "0.5.26"
}
variable "enable_aws_neuron_device_plugin" {
  description = "Enable AWS Neuron Device Plugin"
  type        = bool
  default     = true
}
variable "aws_neuron_device_plugin_version" {
  description = "AWS Neuron Device Plugin chart version"
  type        = string
  default     = "1.12.1"
}
variable "enable_aws_neuron_dra_driver" {
  description = "Enable the AWS Neuron DRA driver (Dynamic Resource Allocation). Requires Kubernetes >= 1.34 and the neuron-dra-static NodePool. Must not share nodes with the Neuron device plugin."
  type        = bool
  default     = false
}
variable "aws_neuron_dra_driver_version" {
  description = "AWS Neuron DRA driver (neuron-helm-chart) chart version"
  type        = string
  default     = "1.12.1"
}
variable "enable_aws_neuron_monitor" {
  description = "Enable AWS Neuron Monitor"
  type        = bool
  default     = true
}
variable "aws_neuron_monitor_version" {
  description = "AWS Neuron Monitor image tag"
  type        = string
  default     = "1.13.1"
}
variable "enable_aws_fsx_csi_driver" {
  description = "Whether or not to deploy the Fsx Driver"
  type        = bool
  default     = false
}
variable "deploy_fsx_volume" {
  description = "Whether or not to deploy the example Fsx Volume"
  type        = bool
  default     = false
}
variable "fsx_pvc_namespace" {
  description = "Namespace for FSx PVC"
  type        = string
  default     = "default"
}
variable "enable_amazon_prometheus" {
  description = "Enable Amazon Prometheus"
  type        = bool
  default     = false
}
variable "enable_amazon_emr" {
  description = "Enable Amazon EMR"
  type        = bool
  default     = false
}
variable "enable_kube_prometheus_stack" {
  description = "Enable Kube Prometheus Stack addon"
  type        = bool
  default     = false
}
variable "kube_prometheus_stack_version" {
  description = "Kube Prometheus Stack version"
  type        = string
  default     = "82.16.0"
}
variable "kube_prometheus_stack_namespace" {
  description = "Namespace for kube-prometheus-stack"
  type        = string
  default     = "kube-prometheus-stack"
}
variable "enable_grafana_operator" {
  description = "Enable Grafana Operator addon"
  type        = bool
  default     = false
}
variable "grafana_operator_version" {
  description = "Grafana Operator chart version"
  type        = string
  default     = "5.16.0"
}
variable "grafana_service_port" {
  description = "Grafana service port"
  type        = number
  default     = 80
}
variable "grafana_admin_password" {
  description = "Grafana admin password. If not set, a random password will be generated."
  type        = string
  default     = ""
  sensitive   = true
}
variable "enable_ai_ml_observability_stack" {
  description = "Enable AI/ML observability addon"
  type        = bool
  default     = false
}
variable "observability_mcp_enabled" {
  description = "Enable AI/ML observability addon MCP servers"
  type        = bool
  default     = false
}
variable "enable_external_dns" {
  description = "Enable External DNS"
  type        = bool
  default     = false
}
variable "enable_argo_workflows" {
  description = "Enable Argo Workflows addon"
  type        = bool
  default     = false
}
variable "enable_argo_events" {
  description = "Enable Argo Events addon"
  type        = bool
  default     = false
}

variable "enable_envoy_ai_gateway" {
  description = "Enable Envoy AI Gateway addon"
  type        = bool
  default     = false
}

variable "enable_envoy_ai_gateway_crds" {
  description = "Enable Envoy AI Gateway CRDs for AI gateway resources"
  type        = bool
  default     = false
}

variable "enable_envoy_gateway" {
  description = "Enable Envoy Gateway addon"
  type        = bool
  default     = false
}

variable "enable_redis" {
  description = "Enable cluster local Redis addon"
  type        = bool
  default     = false
}

variable "enable_mlflow_tracking" {
  description = "Enable MLFlow Tracking"
  type        = bool
  default     = false
}
variable "enable_jupyterhub" {
  description = "Enable JupyterHub"
  type        = bool
  default     = false
}
variable "enable_kuberay_operator" {
  description = "Enable KubeRay Operator"
  type        = bool
  default     = false
}
variable "kuberay_operator_version" {
  description = "KubeRay operator default version"
  type        = string
  default     = "1.5.1"
}
variable "huggingface_token" {
  description = "Hugging Face Secret Token"
  type        = string
  default     = "DUMMY_TOKEN_REPLACE_ME"
  sensitive   = true
}
variable "enable_rayserve_ha_elastic_cache_redis" {
  description = "Flag to enable Ray Head High Availability with Elastic Cache for Redis"
  type        = bool
  default     = false
}

variable "enable_torchx_etcd" {
  description = "Flag to enable etcd deployment for torchx"
  type        = bool
  default     = false
}

variable "enable_mpi_operator" {
  description = "Flag to enable the MPI Operator deployment"
  type        = bool
  default     = false
}
variable "mpi_operator_version" {
  description = "MPI Operator chart version"
  type        = string
  default     = "0.8.0"
}

# AWS Load Balancer Controller Variables
variable "enable_aws_load_balancer_controller" {
  description = "Enable the AWS Load Balancer Controller"
  type        = bool
  default     = true
}

variable "enable_service_mutator_webhook" {
  description = "Enable service-mutator webhook for AWS Load Balancer Controller"
  type        = bool
  default     = false
}

# ArgoCD Addons for ai-on-eks/infra/base/terraform/argocd_addons.tf
variable "enable_nvidia_nim_stack" {
  description = "Flag to enable the NVIDIA NIM Stack addon"
  type        = bool
  default     = false
}

# Flag to enable AIBrix stack
variable "enable_aibrix_stack" {
  description = "Enable AIBrix addon"
  type        = bool
  default     = false
}

# AIBrix version
variable "aibrix_stack_version" {
  description = "AIBrix default version"
  type        = string
  default     = "v0.4.1"
}

variable "enable_leader_worker_set" {
  description = "Flag to enable the LeaderWorkerSet"
  type        = bool
  default     = false
}

variable "leader_worker_set_version" {
  description = "LeaderWorkerSet version"
  type        = string
  default     = "v1.0.0"
}

# kubernetes-sigs/agent-sandbox controller
variable "enable_agent_sandbox" {
  description = "Enable the SIG-Apps agent-sandbox controller (Sandbox / SandboxTemplate / SandboxClaim CRDs and reconciler)"
  type        = bool
  default     = false
}

variable "agent_sandbox_version" {
  description = "kubernetes-sigs/agent-sandbox git ref (tag or branch) for the ArgoCD sync"
  type        = string
  default     = "v1.0.1"
}

# Kube Resource Orchestrator (kro)
variable "enable_kro" {
  description = "Enable kro (Kube Resource Orchestrator) for ResourceGraphDefinition-based composition"
  type        = bool
  default     = false
}

variable "kro_version" {
  description = "kro Helm chart version (oci://registry.k8s.io/kro/charts/kro)"
  type        = string
  default     = "0.9.1"
}

# Cilium CNI (chaining mode on top of AWS VPC CNI)
variable "enable_cilium" {
  description = "Enable Cilium in aws-cni chaining mode for L7 features (FQDN egress filtering via toFQDNs, Hubble flow observability). Standard EKS only — Auto Mode uses native ApplicationNetworkPolicy. Useful for any blueprint that needs Cilium's L7 capabilities, not just agent-sandbox egress enforcement."
  type        = bool
  default     = false
}

variable "cilium_version" {
  description = "Cilium Helm chart version (https://helm.cilium.io/)"
  type        = string
  default     = "1.16.5"
}

# Enable NVIDIA DRA Driver addon
variable "enable_nvidia_dra_driver" {
  description = "Enable NVIDIA DRA Driver addon"
  type        = bool
  default     = false
}

variable "nvidia_dra_driver_version" {
  description = "NVIDIA DRA Driver version"
  type        = string
  default     = "0.5.1"
}

variable "enable_eks_mng_nvidia_gpu" {
  description = "Create the NVIDIA GPU EKS managed node group (g6.4xlarge). Set false in regions/accounts without NVIDIA GPU capacity (e.g. Neuron-only clusters like ap-southeast-4)."
  type        = bool
  default     = false
}

variable "enable_nvidia_gpu_operator" {
  description = <<-EOF
    Enable NVIDIA GPU Operator

    Components deployed:
    - Device Plugin (GPU resource scheduling)
    - DCGM Exporter (GPU metrics and monitoring)
    - Node Feature Discovery (NFD - hardware labeling)
    - GPU Feature Discovery (GFD - GPU-specific labeling)
    - MIG Manager (Multi-Instance GPU partitioning)
    - Operator Controller (lifecycle management)

    Note: Drivers are NOT installed (pre-installed on EKS AMI)
    Use when: Advanced GPU management, MIG partitioning, comprehensive monitoring
  EOF
  type        = bool
  default     = false
}
variable "nvidia_gpu_operator_version" {
  description = "NVIDIA GPU Operator chart version"
  type        = string
  default     = "26.7.2"
}
variable "enable_nvidia_gpu_operator_dcgm_exporter" {
  description = "Enable DCGM Exporter within NVIDIA GPU Operator"
  type        = bool
  default     = true
}
variable "enable_nvidia_gpu_operator_mig_manager" {
  description = "Enable MIG Manager within NVIDIA GPU Operator"
  type        = bool
  default     = true
}

variable "enable_nvidia_device_plugin" {
  description = <<-EOF
    Enable standalone NVIDIA Device Plugin chart
    when GPU Operator is enabled controls if GPU operator installs the device plugin
    when GPU operator is disabled controls if standalone device plugin is installed

    Components deployed:
    - Device Plugin (GPU resource scheduling)
    - GPU Feature Discovery (GFD - GPU-specific labeling)
    - Node Feature Discovery (NFD - hardware detection and labeling)
      └── NFD Garbage Collector
      └── NFD Topology Updater
      └── NFD Worker

    Note: Includes labeling and discovery but NO MIG support or advanced management
    Use when: Need GPU scheduling + node labeling without full operator complexity
  EOF
  type        = bool
  default     = true
}
variable "nvidia_device_plugin_version" {
  description = "NVIDIA device plugin chart version"
  type        = string
  default     = "0.18.2"

}

variable "enable_nvidia_dcgm_exporter" {
  description = <<-EOF
    Enable standalone NVIDIA DCGM Exporter (only when GPU Operator is disabled)

    Components deployed:
    - DCGM Exporter only (GPU metrics collection for Prometheus)

    Note: Requires Device Plugin for GPU detection
    Use when: Need GPU monitoring without full GPU Operator
  EOF
  type        = bool
  default     = true
}

variable "nvidia_dcgm_exporter_version" {
  description = "NVIDIA DCGM Exporter version"
  type        = string
  default     = "4.8.1"
}

variable "nvidia_dcgm_exporter_service_monitor" {
  description = "Enable ServiceMonitor for DCGM Exporter"
  type        = bool
  default     = true
}
# Cert Manager
variable "enable_cert_manager" {
  description = "Enable cert-manager addon"
  type        = bool
  default     = false
}

# MariaDB Operator
variable "enable_mariadb_operator" {
  description = "Enable mariadb-operator addon"
  type        = bool
  default     = false
}

# Slinky Slurm Operator
variable "enable_slurm_operator" {
  description = "Enable slurm-operator addon"
  type        = bool
  default     = false
}

# Langfuse
variable "enable_langfuse" {
  description = "Enable langfuse addon"
  type        = bool
  default     = false
}

# Gitlab
variable "enable_gitlab" {
  description = "Enable gitlab addon"
  type        = bool
  default     = false
}

# Milvus
variable "enable_milvus" {
  description = "Enable Milvus addon"
  type        = bool
  default     = false
}

# Jupyter Enterprise Gateway
variable "enable_jupyter_enterprise_gateway" {
  description = "Enable Jupyter Enterprise Gateway addon"
  type        = bool
  default     = false
}

# MCP Gateway Registry
variable "enable_mcp_gateway_registry" {
  description = "Enable MCP Gateway Registry addon"
  type        = bool
  default     = false
}

# Selenium Grid
variable "enable_selenium_grid" {
  description = "Enable Selenium Grid addon"
  type        = bool
  default     = false
}

# Jupyterhub Specific Variables

# NOTE: You need to use private domain or public domain name with ACM certificate
# AI-on-EKS website docs will show you how to create free public domain name with ACM certificate for testing purpose only
# Example of public domain name(<subdomain-name>.<domain-name>.com): eks.jupyter-doeks.dynamic-dns.com
variable "jupyter_hub_auth_mechanism" {
  type        = string
  description = "Allowed values: cognito, dummy, oauth"
  default     = "dummy"
}

#  Domain name is public so make sure you use a unique while deploying, Only needed if auth mechanism is set to cognito
variable "cognito_custom_domain" {
  description = "Cognito domain prefix for Hosted UI authentication endpoints"
  type        = string
  default     = "eks"
}

# Only needed if auth mechanism is set to cognito
variable "acm_certificate_domain" {
  type        = string
  description = "Enter domain name with wildcard and ensure ACM certificate is created for this domain name, e.g. *.example.com"
  default     = ""
}

# Only needed if auth mechanism is set to cognito or oauth. This is the domain for jupyterhub
variable "jupyterhub_domain" {
  type        = string
  description = "Enter domain name for jupyterhub to be hosted,  e.g. eks.example.com. Only needed if auth mechanism is set to cognito or oauth"
  default     = ""
}

# Only needed if auth mechanism is set to oauth. This is the root path for the oidc endpoints
variable "oauth_domain" {
  type        = string
  description = "Enter oauth domain and endpoint, e.g. https://keycloak.example.com/realms/master/protocol/openid-connect. Only needed if auth mechanism is set to oauth"
  default     = ""
}

# Only needed if auth mechanism is set to oauth. This is the id of the client
variable "oauth_jupyter_client_id" {
  type        = string
  description = "Enter oauth client id for jupyterhub, e.g. jupyterhub. Only needed if auth mechanism is set to oauth"
  default     = ""
}

# Only needed if auth mechanism is set to oauth. This is the secret for the client
variable "oauth_jupyter_client_secret" {
  type        = string
  description = "Enter oauth client secret. Only needed if auth mechanism is set to oauth"
  default     = ""
  sensitive   = true
}

# Only needed if auth mechanism is set to oauth. This is the key to use for looking up the username.
variable "oauth_username_key" {
  type        = string
  description = "oauth field for the username. e.g. 'preferred_username' Only needed if auth mechanism is set to oauth"
  default     = ""
}

# List of role ARNs to add to the KMS policy
variable "kms_key_admin_roles" {
  description = "list of role ARNs to add to the KMS policy"
  type        = list(string)
  default     = []
}

# NVIDIA Dynamo Stack Variables
variable "enable_dynamo_platform" {
  description = "Enable NVIDIA Dynamo Platform"
  type        = bool
  default     = false
}

variable "dynamo_platform_version" {
  description = "NVIDIA Dynamo Platform version"
  type        = string
  default     = "1.7.0"
}
variable "dynamo_platform_namespace" {
  description = "Namespace for NVIDIA Dynamo Platform"
  type        = string
  default     = "dynamo-system"
}

# Enable SOCI snapshotter parallel pull/unpack mode
variable "enable_soci_snapshotter" {
  description = "Enable SOCI snapshotter parallel pull/unpack mode"
  type        = bool
  default     = true
}

# SOCI snapshotter root dir bind to instance store
variable "soci_snapshotter_use_instance_store" {
  description = <<-EOF
    When disabled - Configure the EBS volume used for container resources to be fully optimized: IOPs: 16K, Throughput: 1000MiB/s
    When enabled (default) - Configure SOCI snapshotter root dir to bind to ephemeral storage / instance store"
  EOF
  type        = bool
  default     = true
}

# Configure kernel max_user_namespaces
variable "max_user_namespaces" {
  description = "Configure kernel max_user_namespaces"
  type        = number
  default     = 0
}

# Configure Karpenter NodePool AMI Family
variable "ami_family" {
  description = "Configure the AMI family to be used with Karpenter NodePools"
  type        = string
  default     = "bottlerocket"

  validation {
    condition     = var.ami_family == "bottlerocket" || var.ami_family == "al2023"
    error_message = "The ami_family must be set to either \"bottlerocket\" or \"al2023\"."
  }
}

variable "karpenter_version" {
  description = "Karpenter version"
  type        = string
  default     = "1.15.3"
}

# S3 Model Storage Variables
variable "enable_s3_models_storage" {
  description = "Enable S3 model storage infrastructure"
  type        = bool
  default     = false
}

variable "s3_models_bucket_create" {
  description = "Whether to create a new S3 bucket. If true, creates new bucket. If false, uses existing bucket specified in s3_models_bucket_name"
  type        = bool
  default     = true
}

variable "s3_models_bucket_name" {
  description = "Name of the S3 bucket for storing ML models. If empty, will use naming pattern: {var.name}-models-{account_id}-{region}"
  type        = string
  default     = ""
}

variable "s3_models_sync_sa" {
  description = "Name of the service account for model sync operations (upload/download/delete)"
  type        = string
  default     = "s3-models-sync-sa"
}

variable "s3_models_inference_sa" {
  description = "Name of the service account for model inference operations (read-only)"
  type        = string
  default     = "inference-sa"
}

variable "s3_models_sync_sa_namespace" {
  description = "Namespace for model sync service account"
  type        = string
  default     = "default"
}

variable "s3_models_inference_sa_namespace" {
  description = "Namespace for model inference service account"
  type        = string
  default     = "default"
}

variable "s3_models_additional_buckets" {
  description = "List of additional S3 bucket names that both service accounts should have access to"
  type        = list(string)
  default     = []
}

# Gateway API CRDs
variable "enable_gateway_api_crds" {
  description = "Enable Gateway API CRDs addon"
  type        = bool
  default     = false
}
# Gateway API CRDs version
variable "gateway_api_crds_version" {
  description = "Gateway API CRDs version"
  type        = string
  default     = "1.5.1"
}

# Gateway API Inference Extension CRDs
variable "enable_gateway_api_inference_crds" {
  description = "Enable Gateway API Inference Extension CRDs addon"
  type        = bool
  default     = false
}
# Gateway API Inference Extension CRDs version
variable "gateway_api_inference_crds_version" {
  description = "Gateway API Inference Extension CRDs version"
  type        = string
  default     = "1.5.0"
}

# AgentGateway
variable "enable_agentgateway" {
  description = "Enable AgentGateway addon"
  type        = bool
  default     = false
}
# AgentGateway version
variable "agentgateway_version" {
  description = "AgentGateway chart version"
  type        = string
  default     = "1.0.0"
}

# Istio
variable "enable_istio" {
  description = "Enable Istio addon"
  type        = bool
  default     = false
}
# Istio version
variable "istio_version" {
  description = "Istio version"
  type        = string
  default     = "1.29.1"
}

variable "enable_aws_dranet" {
  description = "Enable AWS DRANET driver addon"
  type        = bool
  default     = false
}
variable "aws_dranet_version" {
  description = "AWS DRANET driver version"
  type        = string
  default     = "1.0.3"
}

variable "capacity_reservation_tags" {
  description = "Tags used by Karpenter EC2NodeClass capacityReservationSelectorTerms to discover EC2 Capacity Reservations (e.g. ODCRs / Capacity Blocks)"
  type        = map(string)
  default = {
    "ai-on-eks" = "true"
  }
}

variable "nodepools" {
  description = "Map of nodepool names to enable/disable"
  type        = map(bool)
  default = {
    gpu                           = true
    neuron                        = true
    gpu-p6e-gb200-36xlarge        = false
    gpu-p6e-gb200-36xlarge-static = false
    neuron-dra-static             = false
  }
}

# KAI Scheduler (GitOps mode via ArgoCD)
variable "enable_kai_scheduler" {
  description = "Enable KAI Scheduler addon"
  type        = bool
  default     = false
}

variable "kai_scheduler_version" {
  description = "KAI Scheduler Helm chart version (OCI chart at ghcr.io/kai-scheduler/kai-scheduler)"
  type        = string
  default     = "0.18.9"
}

# Grove (gang scheduling operator, GitOps mode via ArgoCD)
variable "enable_grove" {
  description = "Enable Grove addon"
  type        = bool
  default     = false
}

variable "grove_version" {
  description = "Grove Helm chart version (OCI chart at ghcr.io/ai-dynamo/grove/grove-charts; the v prefix is added in the ArgoCD Application manifest)"
  type        = string
  default     = "0.2.1-beta1"
}
