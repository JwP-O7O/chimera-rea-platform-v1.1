#!/usr/bin/env bash
# Zero-Deletion Google Drive Synchronization Script for AI Harness Core Project Workboard
set -euo pipefail

PROJECT_DIR="/root/orionx/projects/ai_harness_core"
REMOTE_TARGET="Gdrive:projects/ai_harness_core/"

echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] Starting zero-deletion Google Drive sync for AI Harness Core..."

if [ ! -d "$PROJECT_DIR" ]; then
    echo "Error: Project directory $PROJECT_DIR does not exist."
    exit 1
fi

# Strict zero-deletion sync using rclone copy --update -v
rclone copy "$PROJECT_DIR" "$REMOTE_TARGET" --update -v

echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] Sync complete. All workboard state & artifacts uploaded to $REMOTE_TARGET"
