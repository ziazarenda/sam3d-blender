#include "sam3d/file_integrity.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
    void expect_failure(auto&& operation, const std::string& label)
    {
        try
        {
            operation();
        }
        catch (const std::exception&)
        {
            return;
        }

        throw std::runtime_error("Expected failure was not raised: " + label);
    }
}

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "Usage: file_integrity_test <fixture>\n";
        return 2;
    }

    const std::filesystem::path fixture = argv[1];
    constexpr auto expected_hash =
        "8c5919fbb746b115501e745a8fb1f58e787efd1a401484ff73c233a16f57d94e";

    const auto bundle_root =
        std::filesystem::temp_directory_path() / "sam3d_blender_bundle_integrity_test";
    const auto scoped_root =
        std::filesystem::temp_directory_path() / "sam3d_blender_scoped_integrity_test";

    try
    {
        const auto actual_hash = sam3d::sha256_file(fixture);
        if (actual_hash != expected_hash)
            throw std::runtime_error("SHA-256 calculation returned an unexpected hash");

        sam3d::verify_file(fixture, 21, expected_hash);

        expect_failure(
            [&] { sam3d::verify_file(fixture, 20, expected_hash); },
            "incorrect file size"
        );
        expect_failure(
            [&] { sam3d::verify_file(fixture, 21, std::string(64, '0')); },
            "incorrect SHA-256"
        );
        expect_failure(
            [&] { sam3d::verify_file(fixture, 21, "not-a-hash"); },
            "malformed SHA-256"
        );
        expect_failure(
            [&] {
                sam3d::verify_file(
                    fixture.parent_path() / "missing-file.bin", 21, expected_hash
                );
            },
            "missing file"
        );

        std::filesystem::remove_all(scoped_root);
        std::filesystem::create_directories(scoped_root);

        sam3d::ModelManifest scoped_manifest;
        for (const auto& role : sam3d::required_graph_roles(sam3d::BundleScope::Full))
        {
            sam3d::GraphSpec g;
            g.role = role;
            g.path = role + ".onnx";
            g.bytes = 21;
            g.sha256 = expected_hash;
            scoped_manifest.graphs.push_back(g);
        }
        for (const auto& name : sam3d::required_artifact_names())
        {
            sam3d::ArtifactSpec a;
            a.path = name;
            a.bytes = 21;
            a.sha256 = expected_hash;
            scoped_manifest.artifacts.push_back(a);
            std::filesystem::copy_file(
                fixture, scoped_root / name,
                std::filesystem::copy_options::overwrite_existing
            );
        }
        for (const auto& role : sam3d::required_graph_roles(sam3d::BundleScope::BodyOnly))
        {
            std::filesystem::copy_file(
                fixture, scoped_root / (role + ".onnx"),
                std::filesystem::copy_options::overwrite_existing
            );
        }

        sam3d::verify_model_bundle(
            scoped_root, scoped_manifest, sam3d::BundleScope::BodyOnly
        );
        expect_failure(
            [&] {
                sam3d::verify_model_bundle(
                    scoped_root, scoped_manifest, sam3d::BundleScope::Full
                );
            },
            "full scope with missing hand graphs"
        );
        std::filesystem::remove_all(scoped_root);

        std::filesystem::remove_all(bundle_root);
        std::filesystem::create_directories(bundle_root);

        std::filesystem::copy_file(
            fixture, bundle_root / "test.onnx",
            std::filesystem::copy_options::overwrite_existing
        );
        std::filesystem::copy_file(
            fixture, bundle_root / "fixture.bin",
            std::filesystem::copy_options::overwrite_existing
        );

        sam3d::ModelManifest manifest;
        sam3d::GraphSpec graph;
        graph.role = "test.graph";
        graph.path = "test.onnx";
        graph.bytes = 21;
        graph.sha256 = expected_hash;
        manifest.graphs.push_back(graph);

        sam3d::ArtifactSpec artifact;
        artifact.path = "fixture.bin";
        artifact.bytes = 21;
        artifact.sha256 = expected_hash;
        manifest.artifacts.push_back(artifact);

        sam3d::verify_model_bundle(bundle_root, manifest);

        {
            std::fstream corrupted(
                bundle_root / "test.onnx",
                std::ios::in | std::ios::out | std::ios::binary
            );
            if (!corrupted)
                throw std::runtime_error("Could not open graph fixture");
            corrupted.put('X');
        }

        bool graph_role_reported = false;
        try
        {
            sam3d::verify_model_bundle(bundle_root, manifest);
        }
        catch (const std::exception& error)
        {
            graph_role_reported =
                std::string(error.what()).find("test.graph") != std::string::npos;
        }

        if (!graph_role_reported)
            throw std::runtime_error("Bundle verifier did not report graph role");

        std::filesystem::remove_all(bundle_root);
        std::cout << "File integrity tests passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::filesystem::remove_all(scoped_root);
        std::filesystem::remove_all(bundle_root);
        std::cerr << "File integrity test failed: " << error.what() << std::endl;
        return 1;
    }
}
