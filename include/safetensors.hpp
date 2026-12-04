#pragma once

#include <map>
#include <string>

#include "tensor.hpp"

// Minimal reader/writer for the safetensors format (F32 tensors only):
//   [u64 little-endian header length][JSON header][raw tensor bytes]
struct SafeTensorsFile {
    std::map<std::string, Tensor<float>> tensors;
    std::map<std::string, std::string> metadata;  // "__metadata__" string->string map

    const Tensor<float>& at(const std::string& name) const;
};

SafeTensorsFile load_safetensors(const std::string& path);
void save_safetensors(const std::string& path, const SafeTensorsFile& file);
