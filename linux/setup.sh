set -eu
cd "$(dirname "$0")/.."
mkdir -p build/guest
cd build/guest
curl -fsSL https://registry.npmjs.org/v86/-/v86-0.5.494.tgz | tar xz
for b in seabios vgabios; do curl -fsSL https://raw.githubusercontent.com/copy/v86/master/bios/$b.bin -o $b.bin; done
curl -fsSL https://dl-cdn.alpinelinux.org/alpine/v3.21/releases/x86/netboot/vmlinuz-lts -o kernel
shasum -a 256 -c ../../linux/dependencies.sha256
uv pip install --no-cache --target zig ziglang==0.13.0
