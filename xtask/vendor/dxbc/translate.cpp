// Command-line front end for `Extract::translateShader`: reads one DXBC
// compute shader from argv[1] and writes the SPIR-V module to argv[2].
// Built and run by `cargo xtask extract`; nothing here ships in the layer.

#include "extract/trans.hpp"
#include "util/util_error.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <in.dxbc> <out.spv>\n", argv[0]);
        return 2;
    }

    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    std::vector<uint8_t> bytecode((std::istreambuf_iterator<char>(in)), {});

    try {
        const auto spirv = Extract::translateShader(bytecode);

        std::ofstream out(argv[2], std::ios::binary);
        out.write(reinterpret_cast<const char*>(spirv.data()),
            static_cast<std::streamsize>(spirv.size()));
        out.close();
        if (!out) {
            std::fprintf(stderr, "cannot write %s\n", argv[2]);
            return 1;
        }
    } catch (const dxvk::DxvkError& e) {
        // the translator reports malformed DXBC with DxvkError, which is not a std::exception
        std::fprintf(stderr, "translation of %s failed: %s\n", argv[1], e.message().c_str());
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "translation of %s failed: %s\n", argv[1], e.what());
        return 1;
    }
    return 0;
}
