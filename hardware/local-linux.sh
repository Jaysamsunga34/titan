#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.docker/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"
docker_local() { docker --context desktop-linux "$@"; }
if ! docker_local info >/dev/null 2>&1; then
  echo "Starting Docker Desktop for the ARM64 Linux VM" >&2
  docker_local desktop start --detach
  for ((i=0;i<60;i++)); do
    if docker_local info >/dev/null 2>&1; then break; fi
    sleep 2
  done
fi
arch=$(docker_local info --format '{{.Architecture}}')
case "$arch" in arm64|aarch64) ;; *) echo "Expected ARM64 Linux VM" >&2; exit 1;; esac
tmp=$(mktemp)
ctx=$(mktemp -d)
trap 'rm -f "$tmp"; rm -rf "$ctx"' EXIT
mkdir "$ctx/hardware"
cp hardware/Dockerfile "$ctx/Dockerfile"
cp hardware/compare.py "$ctx/hardware/"
cp titan.py backend.py ir.py reusable.py sme.py microkernel.py "$ctx/"
docker_local build --platform linux/arm64 -t titan-local-benchmark:arm64 "$ctx"
docker_local run --rm --network none --platform linux/arm64 titan-local-benchmark:arm64 > "$tmp"
.venv/bin/python - "$tmp" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d['machine'] in ('aarch64','arm64') and d['mode']=='linux' and len(d['results'])==6
d['environment']='Docker Desktop ARM64 Linux VM'
with open(sys.argv[1],'w') as f:json.dump(d,f,indent=2)
PY
mv "$tmp" hardware/linux-vm.json
