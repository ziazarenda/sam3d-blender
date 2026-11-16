#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace sam3d
{
    enum class BundleScope
    {
        BodyOnly,
        Full
    };

    struct GraphSpec
    {
        std::string role;
        std::filesystem::path path;
        std::uint64_t bytes = 0;
        std::string sha256;
        std::map<std::string, std::string> inputs;
        std::map<std::string, std::string> outputs;
    };

    struct ArtifactSpec
    {
        std::filesystem::path path;
        std::uint64_t bytes = 0;
        std::string sha256;
    };

    struct ModelManifest
    {
        int schema_version = 0;
        std::string contract;
        std::string model_revision;
        std::string precision;
        std::string runner;
        std::string variant;

        std::vector<GraphSpec> graphs;
        std::vector<ArtifactSpec> artifacts;
        std::map<int, std::array<float, 9>> neutral_rotations;
    };

    ModelManifest load_model_manifest(const std::filesystem::path& manifest_path);

    std::vector<std::string> required_graph_roles(BundleScope scope);
    std::vector<std::string> required_artifact_names();

    const GraphSpec& find_graph(
        const ModelManifest& manifest,
        const std::string& role
    );

    std::vector<const GraphSpec*> select_graphs(
        const ModelManifest& manifest,
        BundleScope scope
    );
}
