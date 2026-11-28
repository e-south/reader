#!/usr/bin/env bash
# Exercise each distribution as a public installation outside the source tree.
set -euo pipefail
dist=$(cd "${1:?Pass the directory containing the wheel and sdist}" && pwd)
probe=$(cd "$(dirname "$0")" && pwd)/smoke_experiments.py
shopt -s nullglob
wheels=("$dist"/*.whl)
sdists=("$dist"/*.tar.gz)
if [[ ${#wheels[@]} != 1 || ${#sdists[@]} != 1 ]]; then
    echo 'Expected exactly one wheel and one sdist.' >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
env_dir="$work/env"
for artifact in "${wheels[0]}" "${sdists[0]}"; do
    echo "Testing $(basename "$artifact")"
    python -m venv --clear "$env_dir"
    "$env_dir/bin/python" -m pip --cache-dir "$work/cache" install "$artifact"
    "$env_dir/bin/python" -m pip check
    "$env_dir/bin/python" -I "$probe"
done
