#!/bin/bash
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
inventory=$(mktemp -d)
chmod 755 "$inventory"
terminal=()
if [ -t 1 ]; then
    terminal=(-t)
fi
refresh() {
    local states
    states=$(python3 "$root/tools/campaign.py" inventory 2>/dev/null) || states=null
    printf '{"containers":%s}\n' "$states" > "$inventory/next.json"
    chmod 644 "$inventory/next.json"
    mv "$inventory/next.json" "$inventory/containers.json"
}
refresh
parent=$$
(
    while kill -0 "$parent" 2>/dev/null; do
        sleep 1
        refresh
    done
) &
updater=$!
cleanup() {
    kill "$updater" 2>/dev/null || true
    wait "$updater" 2>/dev/null || true
    rm -rf -- "$inventory"
}
trap cleanup EXIT
podman run --rm "${terminal[@]}" --read-only --memory 1g --cpus 1 --network none \
    -v "$root/tools:/workspace/tools:ro" \
    -v "$root/configs:/workspace/configs:ro" \
    -v "$root/artifacts:/workspace/artifacts:ro" \
    -v "$inventory:/inventory:ro" -v /etc/localtime:/etc/localtime:ro \
    -e PYTHONDONTWRITEBYTECODE=1 localhost/pair-aware:1.1.0 \
    python tools/progress.py --inventory /inventory/containers.json "$@"
