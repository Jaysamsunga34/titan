#!/bin/sh
set -eu
cd "${0%/*}"
./titan --version
./titan digits.titan --inspect
actual=$(./titan digits.titan digits.f32 --classify)
printf 'Expected digits    3 2 5 7 1\nPredicted digits   %s\n' "$actual"
test "$actual" = "3 2 5 7 1"
printf 'PASS\n'
