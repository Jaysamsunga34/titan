set -eu
cd "$(dirname "$0")/../build/guest"
export ZIG_GLOBAL_CACHE_DIR="$PWD/cache" ZIG_LOCAL_CACHE_DIR="$PWD/local"
zig=./zig/ziglang/zig
cp ../../linux/boot.mjs .
../../.venv/bin/python ../../linux/generate.py
$zig cc -target x86-linux-musl -mcpu=pentium4 -std=c++17 -O2 -ffp-contract=off -fno-exceptions -fno-rtti -c kernels.cpp -o kernels.o
$zig cc -target x86-linux-musl -mcpu=pentium4 -O2 -static ../../linux/init.c kernels.o -o init
echo init | cpio -o -H newc > initrd
node boot.mjs
