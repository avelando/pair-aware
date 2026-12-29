#!/bin/bash
root=$(cd "$(dirname "$0")/.." && pwd)
terminal=()
[ -t 0 ] && [ -t 1 ] && terminal=(-it)
exec podman run --rm "${terminal[@]}" --memory 2g -v "$root":/workspace:ro -v /etc/localtime:/etc/localtime:ro -e PYTHONDONTWRITEBYTECODE=1 localhost/pair-aware:1.0.0 python tools/progress.py "$@"
