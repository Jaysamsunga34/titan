set -eu
cd "$(dirname "$0")/.."
mkdir -p build/native-linux
cd build/native-linux
python3 ../../linux/generate.py
clang -O2 -c ../../linux/init.c -o init.o
clang++ -std=c++17 -O2 -ffp-contract=off kernels.cpp init.o -o bench
./bench
