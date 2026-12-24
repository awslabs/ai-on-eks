#!/bin/bash

echo "This destroys the cluster. Delete every PersistentVolumeClaim created with the"
echo "fsx-lustre-efa StorageClass first (kubectl delete pvc ...), otherwise the FSx"
echo "file systems created by the CSI driver are left behind and keep billing."
read -r -p "Have you deleted the FSx PVCs? [y/N] " answer
[ "$answer" = "y" ] || exit 1

# Destroy what ./install.sh deployed. install.sh copies the base Terraform
# into terraform/_LOCAL and applies it there, so the state is there too.
if [ ! -f ./terraform/_LOCAL/cleanup.sh ]; then
  echo "FAILED: terraform/_LOCAL/cleanup.sh not found. Run this from infra/fsx-lustre-efa after ./install.sh."
  exit 1
fi
cd terraform/_LOCAL
source ./cleanup.sh
