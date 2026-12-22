#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
export PATH="$HOME/.docker/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"
make verify-live 2>&1 | tee build/verification-live.log
