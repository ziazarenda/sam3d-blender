#include "sam3d/model_manifest.hpp"

#include <nlohmann/json.hpp>

#include <cctype>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

namespace sam3d
{
    namespace
    {
        using Json = nlohmann::json;

        std::filesystem::path checked_relative_path(const std::string& value)
        {
            const std::filesystem::path path(value);

            if (path.empty() || path.is_absolute())
                throw std::runtime_error("Manifest path must be relative");

            for (const auto& part : path)
            {
                if (part == "..")
                    throw std::runtime_error("Manifest path cannot contain ..");
            }

            return path;
        }

        void validate_sha256(const std::string& hash)
        {
            if (hash.size() != 64)
                throw std::runtime_error("Invalid SHA-256 length");

            for (const unsigned char c : hash)
            {
                if (std::isxdigit(c) == 0)
                    throw std::runtime_error("Invalid SHA-256 character");
            }
        }

        std::map<std::string, std::string> read_tensor_map(const Json& value)
        {
            if (!value.is_object() || value.empty())
                throw std::runtime_error("Invalid graph tensor mapping");

            std::map<std::string, std::string> result;
            for (auto it = value.begin(); it != value.end(); ++it)
            {
                if (!it.value().is_string())
                    throw std::runtime_error("Tensor name must be a string");

                result.emplace(it.key(), it.value().get<std::string>());
            }

            return result;
        }
    }

    ModelManifest load_model_manifest(const std::filesystem::path& manifest_path)
    {
        std::ifstream file(manifest_path);
        if (!file)
            throw std::runtime_error("Cannot open manifest: " + manifest_path.string());

        Json root;
        file >> root;

        ModelManifest manifest;
        manifest.schema_version = root.at("schema_version").get<int>();
        if (manifest.schema_version != 1)
            throw std::runtime_error("Unsupported manifest schema version");

        manifest.contract = root.at("contract").get<std::string>();
        manifest.model_revision = root.at("model_revision").get<std::string>();
        manifest.precision = root.at("precision").get<std::string>();
        manifest.runner = root.at("runner").get<std::string>();
        manifest.variant = root.at("variant").get<std::string>();

        std::set<std::string> roles;
        for (const auto& item : root.at("graphs"))
        {
            GraphSpec graph;
            graph.role = item.at("role").get<std::string>();
            graph.path = checked_relative_path(item.at("path").get<std::string>());
            graph.bytes = item.at("bytes").get<std::uint64_t>();
            graph.sha256 = item.at("sha256").get<std::string>();
            graph.inputs = read_tensor_map(item.at("inputs"));
            graph.outputs = read_tensor_map(item.at("outputs"));

            if (graph.role.empty() || graph.bytes == 0)
                throw std::runtime_error("Invalid graph metadata");

            validate_sha256(graph.sha256);

            if (!roles.insert(graph.role).second)
                throw std::runtime_error("Duplicate graph role: " + graph.role);

            manifest.graphs.push_back(std::move(graph));
        }

        std::set<std::string> artifact_paths;
        for (const auto& item : root.at("artifacts"))
        {
            ArtifactSpec artifact;
            artifact.path = checked_relative_path(item.at("path").get<std::string>());
            artifact.bytes = item.at("bytes").get<std::uint64_t>();
            artifact.sha256 = item.at("sha256").get<std::string>();

            if (artifact.bytes == 0)
                throw std::runtime_error("Invalid artifact size");

            validate_sha256(artifact.sha256);

            if (!artifact_paths.insert(artifact.path.generic_string()).second)
                throw std::runtime_error("Duplicate artifact path");

            manifest.artifacts.push_back(std::move(artifact));
        }

        for (auto it = root.at("neutral_rotations").begin();
             it != root.at("neutral_rotations").end(); ++it)
        {
            std::size_t parsed = 0;
            const int joint = std::stoi(it.key(), &parsed);
            if (parsed != it.key().size() || joint < 0)
                throw std::runtime_error("Invalid neutral rotation joint key: " + it.key());

            if (!it.value().is_array() || it.value().size() != 9)
                throw std::runtime_error("Neutral rotation must contain 9 values");

            std::array<float, 9> rotation{};
            for (std::size_t i = 0; i < rotation.size(); ++i)
            {
                rotation[i] = it.value().at(i).get<float>();
                if (!std::isfinite(rotation[i]))
                    throw std::runtime_error("Neutral rotation contains a non-finite value");
            }

            if (!manifest.neutral_rotations.emplace(joint, rotation).second)
                throw std::runtime_error("Duplicate neutral rotation joint");
        }

        return manifest;
    }

    std::vector<std::string> required_graph_roles(BundleScope scope)
    {
        std::vector<std::string> roles{
            "backbone",
            "token_initializer.body",
            "decoder.body.layer.0",
            "decoder.body.layer.1",
            "decoder.body.layer.2",
            "decoder.body.layer.3",
            "decoder.body.layer.4",
            "decoder.body.layer.5",
            "decoder.body.final_norm",
            "raw_head.body",
            "keypoint_updater.body"
        };

        if (scope == BundleScope::Full)
        {
            roles.insert(roles.end(), {
                "token_initializer.hand",
                "decoder.hand.layer.0",
                "decoder.hand.layer.1",
                "decoder.hand.layer.2",
                "decoder.hand.layer.3",
                "decoder.hand.layer.4",
                "decoder.hand.layer.5",
                "decoder.hand.final_norm",
                "raw_head.hand",
                "keypoint_updater.hand",
                "hand_box_head"
            });
        }

        return roles;
    }

    std::vector<std::string> required_artifact_names()
    {
        return {
            "body_model.lbs",
            "correctives.bin",
            "keypoint_mapping.bin",
            "hand_runtime.bin"
        };
    }

    const GraphSpec& find_graph(
        const ModelManifest& manifest,
        const std::string& role
    )
    {
        for (const auto& graph : manifest.graphs)
        {
            if (graph.role == role)
                return graph;
        }

        throw std::runtime_error("Missing graph role in manifest: " + role);
    }

    std::vector<const GraphSpec*> select_graphs(
        const ModelManifest& manifest,
        BundleScope scope
    )
    {
        const auto roles = required_graph_roles(scope);
        std::vector<const GraphSpec*> selected;
        selected.reserve(roles.size());

        for (const auto& role : roles)
            selected.push_back(&find_graph(manifest, role));

        return selected;
    }
}
