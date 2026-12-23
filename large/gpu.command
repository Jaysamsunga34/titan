#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
.venv/bin/python large/study.py metal >large/metal.tmp 2> >(tee large/metal.log >&2)
mv large/metal.tmp large/metal.json
.venv/bin/python large/report.py
.venv/bin/python dashboard.py
