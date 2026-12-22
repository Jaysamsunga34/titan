titan: main.cpp kernel.cpp conv.cpp int8.cpp static8.cpp graph.hpp packed.hpp
	clang++ -std=c++17 -O3 -ffp-contract=off -mcpu=native -mmacosx-version-min=27.0 -fno-exceptions -fno-rtti -nostdlib++ main.cpp kernel.cpp conv.cpp int8.cpp static8.cpp -o titan
	codesign --verify titan
	otool -L titan
