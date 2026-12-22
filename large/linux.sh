#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! docker --context desktop-linux image inspect titan-local-benchmark:arm64 >/dev/null 2>&1; then
    bash hardware/local-linux.sh >&2
fi
COPYFILE_DISABLE=1 tar --no-xattrs -cf - titan.py backend.py microkernel.py ir.py sme.py reusable.py hardware/compare.py large/study.py large/profile.py large/test_panels.py large/transfer.py |
docker --context desktop-linux run -i --network none --rm -e OMP_NUM_THREADS=1 titan-local-benchmark:arm64 sh -ec 'tar xf -; python large/"$@"' sh "$@"
