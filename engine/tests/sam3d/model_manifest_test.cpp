#include "sam3d/model_manifest.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
    void expect_failure(auto&& op, const std::string& label)
    {
        try
        {
            op();
        }
        catch (const std::exception&)
        {
            return;
        }
        throw std::runtime_error("Expected failure was not raised: " + label);
    }

    nlohmann::json build_synthetic_manifest_json()
    {
        nlohmann::json root;
        root["schema_version"] = 1;
        root["contract"] = "vision-to-pose.sam3d.raw.v1";
        root["model_revision"] = "f7f4ba4f67739e297f291639afb7c59041745367";
        root["precision"] = "mixed";
        root["runner"] = "onnx";
        root["variant"] = "vith";

        const std::string dummy_sha(64, 'a');
        nlohmann::json graphs = nlohmann::json::array();
        for (const auto& role : sam3d::required_graph_roles(sam3d::BundleScope::Full))
        {
            graphs.push_back({
                {"role", role},
                {"path", role == "backbone" ? "vith_backbone_fp16.onnx" : (role + ".onnx")},
                {"bytes", 1024},
                {"sha256", dummy_sha},
                {"inputs", {{"x", "x"}}},
                {"outputs", {{"y", "y"}}}
            });
        }
        root["graphs"] = graphs;

        nlohmann::json artifacts = nlohmann::json::array();
        for (const auto& name : sam3d::required_artifact_names())
        {
            artifacts.push_back({
                {"path", name},
                {"bytes", 512},
                {"sha256", dummy_sha}
            });
        }
        root["artifacts"] = artifacts;

        nlohmann::json neutral = nlohmann::json::object();
        for (int j = 0; j < 127; ++j)
        {
            neutral[std::to_string(j)] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        }
        root["neutral_rotations"] = neutral;
        return root;
    }

    void verify_loaded_manifest(const sam3d::ModelManifest& manifest)
    {
        if (manifest.graphs.size() != 22)
            throw std::runtime_error("Expected 22 graphs");

        if (manifest.artifacts.size() != 4)
            throw std::runtime_error("Expected 4 artifacts");

        if (manifest.neutral_rotations.size() != 127)
            throw std::runtime_error("Expected 127 neutral rotations");

        const auto backbone = std::find_if(
            manifest.graphs.begin(),
            manifest.graphs.end(),
            [](const auto& graph) { return graph.role == "backbone"; }
        );
        if (backbone == manifest.graphs.end())
            throw std::runtime_error("Backbone graph is missing");

        if (backbone->path != "vith_backbone_fp16.onnx")
            throw std::runtime_error("Unexpected backbone filename");

        const auto body_graphs = sam3d::select_graphs(manifest, sam3d::BundleScope::BodyOnly);
        if (body_graphs.size() != 11)
            throw std::runtime_error("Expected 11 body-only graphs");

        for (const auto* graph : body_graphs)
        {
            if (graph->role.find("hand") != std::string::npos)
                throw std::runtime_error("BodyOnly selection included hand graph: " + graph->role);
        }

        if (sam3d::select_graphs(manifest, sam3d::BundleScope::Full).size() != 22)
            throw std::runtime_error("Expected 22 full-scope graphs");
    }
}

int main(int argc, char* argv[])
{
    if (argc == 2)
    {
        try
        {
            const auto manifest = sam3d::load_model_manifest(argv[1]);
            verify_loaded_manifest(manifest);
            std::cout << "Manifest (" << argv[1] << "): OK\n";
            return 0;
        }
        catch (const std::exception& error)
        {
            std::cerr << "Manifest test failed: " << error.what() << "\n";
            return 1;
        }
    }

    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "sam3d_blender_manifest_test";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    try
    {
        const auto valid_path = tmp_dir / "valid.json";
        {
            std::ofstream out(valid_path);
            out << build_synthetic_manifest_json().dump(2);
        }
        const auto manifest = sam3d::load_model_manifest(valid_path);
        verify_loaded_manifest(manifest);

        // Reject path traversal
        auto bad_path_json = build_synthetic_manifest_json();
        bad_path_json["graphs"][0]["path"] = "../escape.onnx";
        const auto bad_path = tmp_dir / "bad_path.json";
        {
            std::ofstream out(bad_path);
            out << bad_path_json.dump();
        }
        expect_failure([&] { (void)sam3d::load_model_manifest(bad_path); }, "path traversal");

        // Reject unsupported schema version
        auto bad_ver_json = build_synthetic_manifest_json();
        bad_ver_json["schema_version"] = 2;
        const auto bad_ver = tmp_dir / "bad_ver.json";
        {
            std::ofstream out(bad_ver);
            out << bad_ver_json.dump();
        }
        expect_failure([&] { (void)sam3d::load_model_manifest(bad_ver); }, "schema version");

        // Reject invalid sha256
        auto bad_sha_json = build_synthetic_manifest_json();
        bad_sha_json["artifacts"][0]["sha256"] = "xyz";
        const auto bad_sha = tmp_dir / "bad_sha.json";
        {
            std::ofstream out(bad_sha);
            out << bad_sha_json.dump();
        }
        expect_failure([&] { (void)sam3d::load_model_manifest(bad_sha); }, "invalid sha256");

        std::filesystem::remove_all(tmp_dir);
        std::cout << "Manifest tests passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::filesystem::remove_all(tmp_dir);
        std::cerr << "Manifest test failed: " << error.what() << "\n";
        return 1;
    }
}
