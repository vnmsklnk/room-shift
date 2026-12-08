#!/usr/bin/env bash
set -euo pipefail
launch_dir=$PWD
cd "$(dirname "$0")"
source scene_changes/environment.sh
module=scene_changes
if [[ ${1:-} == --eval ]]; then
    module=eval.run_validation
    shift
fi
ROOMSHIFT_LAUNCH_DIR="$launch_dir" exec .venv/bin/python -B -m "$module" "$@"
