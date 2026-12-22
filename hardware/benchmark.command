#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
exec > >(tee hardware/session.log) 2>&1
export PATH="$HOME/.docker/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"
modes=()
status=0
if bash hardware/run.sh metal; then modes+=(metal); else status=1; fi
if bash hardware/run.sh linux; then
  modes+=(linux)
elif bash hardware/local-linux.sh; then
  modes+=(linux-vm)
  echo "Only virtualized ARM Linux available. Remote host unavailable."
  status=1
else
  status=1
fi
if (("${#modes[@]}")); then
  .venv/bin/python hardware/summary.py "${modes[@]}" > hardware/latest.md || exit 1
  cat hardware/latest.md
else
  echo "No measured targets on this attempt." >&2
fi
exit "$status"
