#!/bin/bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
case "$1" in
metal|cpu) .venv/bin/python hardware/compare.py "$1" > "$tmp" ;;
linux)
 : "${TITAN_LINUX_HOST:?Set TITAN_LINUX_HOST to an authorized SSH alias}"
 tar -cf - hardware/compare.py titan.py backend.py ir.py reusable.py sme.py microkernel.py |
 ssh -o BatchMode=yes -o ConnectTimeout=12 "$TITAN_LINUX_HOST" 'set -eu
 d=$(mktemp -d)
 trap "rm -rf -- $d" EXIT
 cd "$d"
 tar xf -
 OMP_NUM_THREADS=1 python3 hardware/compare.py linux' > "$tmp" ;;
*) exit 2 ;;
esac
.venv/bin/python -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["mode"]==sys.argv[2] and len(d["results"])==6' "$tmp" "$1"
mv "$tmp" "hardware/$1.json"
