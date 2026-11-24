#!/usr/bin/env bash
# Zero-Deletion Local Mirror & Google Drive Synchronization Script for Chimera AI Harness Workboard
set -euo pipefail

PRIMARY_DIR="/data/data/com.termux/files/home/teamwork_projects/chimera_harness_design"
MIRROR_DIR="/data/data/com.termux/files/home/ai_harness_core"
REMOTE_TARGET="${CHIMERA_RCLONE_REMOTE:-Gdrive:projects/ai_harness_core/}"

echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] Starting zero-deletion sync for Chimera AI Harness..."

if [ ! -d "$PRIMARY_DIR" ]; then
    echo "Error: Primary directory $PRIMARY_DIR does not exist." >&2
    exit 1
fi

mkdir -p "$MIRROR_DIR"

# 1. Zero-deletion local mirror sync (update-only, never deletes)
for FILE in AI_HARNESS_WORKBOARD.md workboard_state.json workboard_history.jsonl dag_workboard_engine.py sync_harness_drive.sh; do
    if [ -f "$PRIMARY_DIR/$FILE" ]; then
        cp -u -p "$PRIMARY_DIR/$FILE" "$MIRROR_DIR/$FILE"
    fi
done
echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] Local mirror synced: $PRIMARY_DIR -> $MIRROR_DIR"

# 2. Zero-deletion Google Drive sync via rclone copy --update -v (when available & configured)
if ! command -v rclone >/dev/null 2>&1; then
    echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] rclone not installed; local mirror complete, cloud upload skipped."
    echo "To enable cloud sync in Termux: pkg install rclone && rclone config (create remote 'Gdrive')."
    exit 0
fi

REMOTE_NAME="${REMOTE_TARGET%%:*}:"
if ! rclone listremotes 2>/dev/null | grep -qxF "$REMOTE_NAME"; then
    echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] rclone remote '$REMOTE_NAME' not configured; local mirror complete, cloud upload skipped."
    exit 0
fi

rclone copy "$MIRROR_DIR" "$REMOTE_TARGET" --update -v
echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] Cloud sync complete: $MIRROR_DIR -> $REMOTE_TARGET"
