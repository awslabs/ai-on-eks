---
sidebar_label: Accelerating model loading with FSx for Lustre over EFA
---

# Accelerating model loading with FSx for Lustre over EFA

The previous pages address the *image* half of cold start. Once large model artifacts are
[decoupled from the image](./1-reduce-container-image-size/14-decoupling-model-artifacts.md) and placed on shared
storage, a second cost appears: reading those weights into GPU memory when a pod starts. Whether that read matters
depends on your model size and storage. Measure it before you choose a solution.

[Amazon FSx for Lustre](https://docs.aws.amazon.com/fsx/latest/LustreGuide/what-is.html) supports
[Elastic Fabric Adapter (EFA)](https://docs.aws.amazon.com/fsx/latest/LustreGuide/efa-file-systems.html), which AWS
recommends for file systems that need more than 10 GBps of throughput. EFA uses an OS-bypass network path and the
Scalable Reliable Datagram (SRD) protocol to raise throughput per client instance. This guide describes how to use it
with Amazon Elastic Kubernetes Service (Amazon EKS).

## Is FSx for Lustre the right tool for your model loading?

Decide this first. An EFA-enabled FSx for Lustre file system has properties that make it a poor fit for some
workloads:

- **Single Availability Zone.** The file system and every EFA client must be in the same Availability Zone (AZ). A deployment that must
  scale across AZs needs one file system per AZ, or a different mechanism.
- **Provisioned capacity and throughput.** You pay for the provisioned storage and throughput tier whether or not
  weights are being read. If a file system exists only to serve model weights at pod start, compare its cost with the
  time-to-ready it saves.
- **Create-time decisions.** EFA cannot be enabled or disabled on an existing file system, and the throughput tier of
  an EFA-enabled file system cannot be changed.
- **Not every cold start is storage-bound.** After the read, weights still move to the GPUs and are distributed
  across them, and engines may compile or warm up. Measure where your own cold start spends time before
  choosing a solution.

Compare against other approaches for your model size and scale-out pattern, for example streaming weights directly
from Amazon S3 into the inference engine, or sharing weights between workers over RDMA (see the ModelExpress usage in
the [NVIDIA Dynamo blueprint](../../blueprints/inference/framework-guides/GPUs/nvidia-dynamo.md)). FSx for Lustre
over EFA is a good fit when several workloads already share a Lustre file system, or when you need a POSIX file system
with high throughput per client in one AZ.

## Requirements

These come from the Amazon FSx for Lustre documentation on
[EFA-enabled file systems](https://docs.aws.amazon.com/fsx/latest/LustreGuide/efa-file-systems.html),
[EFA-enabled security groups](https://docs.aws.amazon.com/fsx/latest/LustreGuide/limit-access-security-groups.html#efa-security-groups)
and [configuring EFA clients](https://docs.aws.amazon.com/fsx/latest/LustreGuide/configure-efa-clients.html).
Check them for current values before you deploy.

**File system**

- Deployment type `PERSISTENT_2` with a metadata configuration.
- An AWS Region that supports EFA-enabled `PERSISTENT_2` file systems. See
  [Deployment type availability](https://docs.aws.amazon.com/fsx/latest/LustreGuide/using-fsx-lustre.html#persistent-deployment-regions).
  Availability can differ by throughput tier, so choose the tier from that table for your Region.

**Client nodes**

- An EC2 instance type (Nitro v4 or later) and operating system that FSx for Lustre supports for EFA clients. The
  supported instance types and operating system versions change over time, so see
  [Configuring EFA clients](https://docs.aws.amazon.com/fsx/latest/LustreGuide/configure-efa-clients.html) for the
  current list. Amazon Linux 2023, which the EKS-optimized AMI uses, is on it. Bottlerocket is not listed there.
- The Lustre client and the EFA driver installed, and the Lustre client configured for EFA. The Deep Learning AMI has
  the Lustre client and the EFA driver pre-installed, but you still configure the client for EFA. For other images, add
  all three steps in the node bootstrap or the node image, and confirm what your AMI already includes. See
  [Prepare the nodes](#prepare-the-nodes) for what we found on the EKS-optimized AMI.

**Network placement**

- The client and the file system must be in the **same Availability Zone**.
- The client's subnet and the file system's subnet must be in the **same `/16` CIDR range**, which means their IPv4
  addresses share the same first two octets. The documentation example: a client in `10.24.34.0/24` can use EFA with
  a file system in `10.24.56.0/24`, but not with one in `10.25.34.0/24`.
- The two subnets do not have to be the same subnet. In the documentation example, both are `/24` subnets within the
  same `/16` range. The requirement is stated as the shared first two octets of their IPv4 addresses.

The timings and throughput figures in this guide come from our own tests. They show the difference between EFA and
TCP in those setups. Your numbers depend on the instance type, file sizes, stripe layout and file system size.

If the placement rule is not met, the mount can still succeed, because metadata traffic uses TCP. We tested this on a
`c6i.32xlarge` with the file system in a different `/16` than the node and everything else unchanged. The mount
succeeded, and the client's connection to the file system's object storage server (OSS) stayed in `CONNECTING` for
about six minutes before the data moved over TCP. The EFA counters did not change. A job that took 30 seconds with matching
subnets took almost ten minutes.

**Security groups**

- The file system and client security groups must allow all traffic to and from each other, and the file system
  security group must allow all traffic to and from itself.
- Rules must reference **security group IDs**. CIDR-based rules, including `0.0.0.0/0`, do not satisfy the EFA
  requirement even when they allow all traffic.
- If the file system and the clients share one security group with self-referencing all-traffic rules, that single
  group satisfies both sides.
- On EKS, the default [cluster security group](https://docs.aws.amazon.com/eks/latest/userguide/sec-group-reqs.html)
  has an inbound all-traffic rule from itself. For clusters on Kubernetes 1.33 or later, it also has an outbound
  all-traffic rule to itself, which the EKS documentation lists as being for EFA traffic. EKS adds that rule to new
  clusters and to existing clusters when they upgrade to 1.33 or later. Using the cluster security group for both the
  nodes and the file system satisfies this requirement. Check that the outbound rule is present on your cluster. FSx
  requires the file system security group to allow all traffic to and from itself, and in our test, reads from the file
  system stalled when this outbound rule was missing.

**Other limits**

- Metadata traffic between clients and the file system always uses TCP.
- One file system supports at most 8192 EFA connections across all client instances. Each configured EFA interface on
  a client counts as one connection.

## Architecture on EKS

Place the file system in the same subnet as your GPU nodes, or in another subnet in the same Availability Zone and
`/16` range. The AI on EKS base cluster launches nodes in one private subnet per Availability Zone, taken from its
secondary CIDR ranges. If you create the file system in that subnet for your chosen AZ, both requirements hold, and the
node pools do not need to be tied to a subnet.

```mermaid
flowchart LR
    subgraph az["One Availability Zone, one /16 CIDR range"]
        fsx[("FSx for Lustre<br/>EFA enabled")]
        node["GPU node<br/>Lustre client + EFA"]
        fsx <-->|"data over EFA<br/>metadata over TCP"| node
    end
```

Create the file system from Kubernetes with a `StorageClass` and a `PersistentVolumeClaim`, using the
[FSx CSI driver's dynamic provisioning](https://github.com/kubernetes-sigs/aws-fsx-csi-driver/tree/master/examples/kubernetes/efa),
instead of creating it in Terraform:

- A file system that cannot be created (for example, because FSx rejects the request for the chosen configuration)
  fails the PVC, not the cluster Terraform state.
- The AZ is chosen per workload by the `StorageClass` subnet, which keeps the cluster node pools generic.
- The file system lifecycle follows the PVC and the `StorageClass` `reclaimPolicy`.

```yaml
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata:
  name: fsx-lustre-efa
provisioner: fsx.csi.aws.com
parameters:
  subnetId: <subnet in the same AZ and /16 as the GPU nodes>
  securityGroupIds: <security group with all-traffic self-referencing rules>
  deploymentType: PERSISTENT_2
  perUnitStorageThroughput: "1000"        # choose from the availability table for your Region
  metadataConfigurationMode: AUTOMATIC
  efaEnabled: "true"
  fileSystemTypeVersion: "2.15"
reclaimPolicy: Delete
volumeBindingMode: Immediate
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: fsx-lustre-efa
spec:
  accessModes: [ReadWriteMany]
  storageClassName: fsx-lustre-efa
  resources:
    requests:
      storage: 4800Gi                      # size for your data and throughput; see below
```

With `PERSISTENT_2` and EFA, the storage per OSS depends on the throughput tier (for example 4.8 TiB per OSS at
1000 MBps per TiB, according to the
[file system documentation](https://docs.aws.amazon.com/fsx/latest/LustreGuide/using-fsx-lustre.html)). Capacity
therefore affects both cost and how many OSS your data and throughput are spread across.

A runnable reference that implements this pattern (node pools and a helper script) is in the
[`infra/fsx-lustre-efa`](https://github.com/awslabs/ai-on-eks/tree/main/infra/fsx-lustre-efa) blueprint.

## Prepare the nodes

Before a pod can mount the file system over EFA, the node needs the Lustre client installed and configured for EFA.
Without that configuration the volume still mounts, but data moves over TCP.

### What the EKS-optimized AL2023 AMI includes

We launched a `c6i.32xlarge` node with no custom bootstrap (Kubernetes 1.36, Amazon Linux 2023.12.20261118, kernel
6.18.62) and checked the result:

- **Included:** the EFA driver (`efa` 3.3.1g), and the Lustre kernel modules (`lustre` 2.15.6 and `lnet`), including the
  EFA transport (`kefalnd` 1.2.6).
- **Not included:** the Lustre userspace tools (`lctl`, `lnetctl`, `lfs`, `mount.lustre`), and the LNet configuration
  that adds the EFA interface.

On that unconfigured node, the mount succeeded, LNet listed only a `tcp` interface, and the EFA hardware counters stayed
at zero. A 64 GiB read ran at about 590 MiB/s. After the bootstrap below, the same read ran at about 4,681 MiB/s over
EFA.

### Configure the node

To configure a node for EFA on this AMI, complete the following steps. The steps follow
[Configuring EFA clients](https://docs.aws.amazon.com/fsx/latest/LustreGuide/configure-efa-clients.html).

1. Install the `lustre-client` package, which is available from the Amazon Linux 2023 repository:

   ```bash
   dnf install -y lustre-client
   ```

1. Download and run the configuration script:

   ```bash
   curl -fsSL -O https://docs.aws.amazon.com/fsx/latest/LustreGuide/samples/configure-efa-fsx-lustre-client.zip
   unzip -q configure-efa-fsx-lustre-client.zip
   (cd configure-efa-fsx-lustre-client && ./setup.sh)
   ```

The configuration script must load the Lustre modules itself. If another component loads the `libcfs` module before the
script runs, the script exits with an error. To resolve it, unload the Lustre modules and run the script again.

You do not need the FSx installation script's EFA option on this AMI. That script installs the EFA driver only if it is
missing or older than version 2.12.1, and the AMI already has a newer driver.

With Karpenter, put these commands in the `userData` of the `EC2NodeClass` (`karpenter.k8s.aws/v1`). The
`infra/fsx-lustre-efa` blueprint does this. EKS Auto Mode uses a different node class resource. The configuration
script is downloaded each time a node boots. For a production fleet, include both steps in your node image, so that node
startup is repeatable and does not depend on a download during scale-out.

:::note
If a step fails, the node can still join the cluster without EFA, and the volume still mounts over TCP. Run the
checks in the next section on every node you create.
:::

### Tested configurations

We ran this sequence on both EKS-optimized AL2023 variants:

- **Standard AMI, `c6i.32xlarge`:** LNet listed an `efa` interface, and the 64 GiB read moved over EFA.
- **NVIDIA AMI (`amazon-eks-node-al2023-x86_64-nvidia-1.36-v20261119`), `p5.48xlarge` Spot Instance:** the bootstrap
  added only the `lustre-client` package. LNet came up with 8 EFA interfaces, and a 64 GiB read moved exactly 64 GiB on
  the EFA hardware counters.
- **NVIDIA AMI (same release), `p6-b200.48xlarge` Spot Instance:** LNet came up with 8 EFA interfaces, a 64 GiB read
  moved exactly 64 GiB on the EFA hardware counters, and the storage connection was in the `FULL` state with one
  connection attempt.

Other AMI releases and operating systems can differ, so check yours.

## Verify that EFA is in use

A successful mount does not show which network carries the data. Run the following commands on a node while a pod is
using the volume. When no pod uses the volume, the node unmounts it, and the `lctl get_param` command reports no
parameters:

```bash
# The output lists the EFA network and its EFA interfaces
sudo lnetctl net show

# EFA hardware counters, summed over the devices; rdma_read_bytes increases while data is read
cat /sys/class/infiniband/<device>/ports/1/hw_counters/rdma_read_bytes

# State of the connections to the object storage servers (OSS); a healthy connection is FULL with few connection attempts
sudo lctl get_param -n osc.*.import | grep -E "state:|connection_attempts"
```

If the counters stay flat while data is read, the data is not using EFA. If a connection stays in `CONNECTING` for a
long time, reads stall while the client retries. Check, in order: same AZ, same first two octets of the client and
file system subnets, security group rules that reference security group IDs, and that the Lustre client was configured
for EFA on that node.

## Tuning

Amazon FSx for Lustre spreads file data across object storage targets (OSTs) according to each file's stripe layout, so
the layout of the model directory affects read parallelism. A file's layout is set when the file is created. Set the
layout on the directory with `lfs setstripe` before you write the model weights. It applies to new files and does not
change files that already exist. To change the layout of an existing file, use `lfs migrate`. Test with your own model
files, because the right stripe count depends on file sizes and how many readers access them.

After you increase the storage capacity of a file system, FSx rebalances data across the existing and new file servers
in the background. Performance can decrease while rebalancing runs.
