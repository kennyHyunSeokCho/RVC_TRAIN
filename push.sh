#!/bin/bash
set -euo pipefail

REMOTE_URL=""
REMOTE_NAME="runpod"
BRANCH="main"
ONLY_RUNPOD_TRAIN=false

usage() {
  echo "Usage: $0 --remote-url <url> [--branch main] [--only-runpod-train true|false]" >&2
}

while [[ $# -gt 0 ]]; do
  case $1 in
    --remote-url)
      REMOTE_URL=$2; shift 2;;
    --branch)
      BRANCH=$2; shift 2;;
    --only-runpod-train)
      ONLY_RUNPOD_TRAIN=$2; shift 2;;
    -h|--help)
      usage; exit 0;;
    *)
      echo "Unknown arg: $1" >&2; usage; exit 1;;
  esac
done

if [[ -z "$REMOTE_URL" ]]; then
  echo "[ERROR] --remote-url is required" >&2
  usage
  exit 1
fi

echo "[INFO] Ensure remote '$REMOTE_NAME' exists -> $REMOTE_URL"
if git remote get-url "$REMOTE_NAME" >/dev/null 2>&1; then
  git remote set-url "$REMOTE_NAME" "$REMOTE_URL"
else
  git remote add "$REMOTE_NAME" "$REMOTE_URL"
fi

if [[ "$ONLY_RUNPOD_TRAIN" == "true" ]]; then
  echo "[INFO] Pushing runpod_train/ as repository root using subtree split"
  TMP_BRANCH="runpod-train-branch"
  git subtree split --prefix=runpod_train -b "$TMP_BRANCH" || true
  git push -f "$REMOTE_NAME" "$TMP_BRANCH":"$BRANCH"
  git branch -D "$TMP_BRANCH" || true
else
  echo "[INFO] Pushing entire repository to '$REMOTE_NAME' -> $BRANCH"
  git push "$REMOTE_NAME" "$BRANCH"
fi

echo "[INFO] Done."


