#!/usr/bin/env bash
# Run every tutorial notebook as a plain script, each in its own process. Every tutorial runs
# even when an earlier one fails; the script fails if any of them did.
set -uo pipefail
cd "$(dirname "$0")/.."
failed=()
for notebook in tutorials/[0-9]*.py; do
    echo "== $notebook"
    if ! uv run python "$notebook" > /dev/null; then
        failed+=("$notebook")
    fi
done
if [ ${#failed[@]} -gt 0 ]; then
    echo "failed: ${failed[*]}"
    exit 1
fi
echo "all tutorials ran"
