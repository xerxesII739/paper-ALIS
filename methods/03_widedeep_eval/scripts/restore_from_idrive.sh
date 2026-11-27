#!/usr/bin/env bash
# Restore /workspace data backed up to iDrive e2 (S3-compatible) onto a fresh pod.
#
# Usage:
#   IDRIVE_ACCESS_KEY=... IDRIVE_SECRET_KEY=... ./restore_from_idrive.sh [destination]
#
# Required env vars:
#   IDRIVE_ACCESS_KEY, IDRIVE_SECRET_KEY   -- from your iDrive e2 dashboard
#
# Optional env vars (defaults match the original backup):
#   IDRIVE_ENDPOINT   (default: s3.us-west-2.idrivee2.com)
#   IDRIVE_REGION     (default: us-west-2)
#   IDRIVE_BUCKET     (default: capstone10-1)
#
# `destination` defaults to /workspace.
set -euo pipefail

: "${IDRIVE_ACCESS_KEY:?Set IDRIVE_ACCESS_KEY (from your iDrive e2 dashboard)}"
: "${IDRIVE_SECRET_KEY:?Set IDRIVE_SECRET_KEY (from your iDrive e2 dashboard)}"
IDRIVE_ENDPOINT="${IDRIVE_ENDPOINT:-s3.us-west-2.idrivee2.com}"
IDRIVE_REGION="${IDRIVE_REGION:-us-west-2}"
IDRIVE_BUCKET="${IDRIVE_BUCKET:-capstone10-1}"
DEST="${1:-/workspace}"

if ! command -v rclone >/dev/null 2>&1; then
    echo "rclone not found -- installing..."
    curl -fsSL https://rclone.org/install.sh | bash
fi

mkdir -p "$HOME/.config/rclone"
cat > "$HOME/.config/rclone/rclone.conf" << EOF
[idrive]
type = s3
provider = Other
access_key_id = ${IDRIVE_ACCESS_KEY}
secret_access_key = ${IDRIVE_SECRET_KEY}
endpoint = ${IDRIVE_ENDPOINT}
region = ${IDRIVE_REGION}
EOF
chmod 600 "$HOME/.config/rclone/rclone.conf"

echo "Pulling idrive:${IDRIVE_BUCKET}/workspace -> ${DEST} ..."
mkdir -p "$DEST"
rclone copy "idrive:${IDRIVE_BUCKET}/workspace" "$DEST" -P --transfers 8

echo "Done. Restored into ${DEST}"
