#pragma once

#include "sam3d/model_manifest.hpp"

#include <cstdint>
#include <filesystem>
#include <string>

namespace sam3d
{
    std::string sha256_file(const std::filesystem::path& path);

    void verify_file(
        const std::filesystem::path& path,
        std::uint64_t expected_bytes,
        const std::string& expected_sha256
    );

    void verify_model_bundle(
        const std::filesystem::path& bundle_root,
        const ModelManifest& manifest
    );

    void verify_model_bundle(
        const std::filesystem::path& bundle_root,
        const ModelManifest& manifest,
        BundleScope scope
    );
}
