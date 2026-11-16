#include "sam3d/mhr_runtime.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace
{
    template <typename T>
    void write_vec(std::ofstream& out, const std::vector<T>& data)
    {
        if (!data.empty())
        {
            out.write(
                reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size() * sizeof(T))
            );
        }
    }

    void expect_close(float actual, float expected, const char* label)
    {
        if (std::abs(actual - expected) > 1e-4f)
        {
            throw std::runtime_error(
                std::string(label) + ": expected " + std::to_string(expected) +
                ", got " + std::to_string(actual)
            );
        }
    }

    void expect_failure(auto&& fn, const char* label)
    {
        try
        {
            fn();
        }
        catch (const std::exception&)
        {
            return;
        }
        throw std::runtime_error(std::string("Expected failure not raised: ") + label);
    }

    void write_synthetic_bundle(
        const std::filesystem::path& dir,
        bool corrupt_lbs_magic = false
    )
    {
        std::filesystem::create_directories(dir);

        // 1. body_model.lbs
        {
            std::ofstream out(dir / "body_model.lbs", std::ios::binary);
            std::vector<std::uint32_t> hdr{
                corrupt_lbs_magic ? 0xDEADBEEFu : sam3d::kLbsMagic,
                sam3d::kLbsVersion,
                sam3d::kMhrJointCount,
                sam3d::kMhrSkinEntryCount,
                sam3d::kMhrVertexCount,
                sam3d::kMhrShapeCoeffCount,
                sam3d::kMhrFaceCoeffCount,
                sam3d::kMhrParameterColumnCount
            };
            write_vec(out, hdr);

            std::vector<float> param_tx(
                sam3d::kMhrJointCount * 7 * sam3d::kMhrParameterColumnCount, 0.0f
            );
            // param[0] -> joint 1 local tx; param[1] -> joint 2 local rx (rad)
            param_tx[(1 * 7 + 0) * sam3d::kMhrParameterColumnCount + 0] = 1.0f;
            param_tx[(2 * 7 + 3) * sam3d::kMhrParameterColumnCount + 1] = 1.0f;
            write_vec(out, param_tx);

            std::vector<float> joint_offsets(sam3d::kMhrJointCount * 3, 0.0f);
            joint_offsets[1 * 3 + 0] = 10.0f;
            write_vec(out, joint_offsets);

            std::vector<float> joint_prerot(sam3d::kMhrJointCount * 4, 0.0f);
            for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
                joint_prerot[j * 4 + 3] = 1.0f;
            write_vec(out, joint_prerot);

            std::vector<std::int32_t> parents(sam3d::kMhrJointCount, 0);
            parents[0] = -1;
            parents[2] = 1;
            write_vec(out, parents);

            std::vector<float> inv_bind(sam3d::kMhrJointCount * 8, 0.0f);
            for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
            {
                inv_bind[j * 8 + 6] = 1.0f;
                inv_bind[j * 8 + 7] = 1.0f;
            }
            write_vec(out, inv_bind);

            std::vector<std::int32_t> skin_j(sam3d::kMhrSkinEntryCount, 0);
            skin_j[0] = 1;
            write_vec(out, skin_j);

            std::vector<float> skin_w(sam3d::kMhrSkinEntryCount, 0.0f);
            skin_w[0] = 1.0f;
            write_vec(out, skin_w);

            std::vector<std::int32_t> skin_v(sam3d::kMhrSkinEntryCount, 0);
            write_vec(out, skin_v);

            std::vector<float> base_shape(sam3d::kMhrVertexCount * 3, 0.0f);
            base_shape[0] = 1.0f;
            base_shape[1] = 2.0f;
            base_shape[2] = 3.0f;
            write_vec(out, base_shape);

            std::vector<float> shape_vecs(
                sam3d::kMhrShapeCoeffCount * sam3d::kMhrVertexCount * 3, 0.0f
            );
            shape_vecs[0] = 5.0f;  // shape coeff 0 moves vertex 0 x by 5
            write_vec(out, shape_vecs);

            std::vector<float> face_vecs(
                sam3d::kMhrFaceCoeffCount * sam3d::kMhrVertexCount * 3, 0.0f
            );
            face_vecs[1] = 3.0f;  // face coeff 0 moves vertex 0 y by 3
            write_vec(out, face_vecs);

            write_vec(out, std::vector<float>(68, 0.0f));
            write_vec(out, std::vector<float>(28 * 68, 0.0f));
            write_vec(out, std::vector<float>(54, 0.0f));
            write_vec(out, std::vector<float>(54 * 54, 0.0f));
            write_vec(out, std::vector<std::int32_t>(27, 0));
            write_vec(out, std::vector<std::int32_t>(27, 0));
        }

        // 2. correctives.bin (1 entry in each layer: joint 2 rx feature -> vertex 0 z += 4)
        {
            std::ofstream out(dir / "correctives.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                sam3d::kCorrectivesMagic, sam3d::kCorrectivesVersion
            });
            write_vec(out, std::vector<std::int32_t>{
                static_cast<std::int32_t>(sam3d::kMhrJointCount),
                static_cast<std::int32_t>(sam3d::kMhrVertexCount),
                static_cast<std::int32_t>(sam3d::kMhrCorrectiveFeatureCount),
                static_cast<std::int32_t>(sam3d::kMhrCorrectiveHiddenCount),
                static_cast<std::int32_t>(sam3d::kMhrVertexCount * 3),
                1,
                1
            });
            // joint 2 rx feature index 5 = cy * sx = sin(rx)
            write_vec(out, std::vector<std::int32_t>{0});
            write_vec(out, std::vector<std::int32_t>{5});
            write_vec(out, std::vector<float>{2.0f});
            write_vec(out, std::vector<std::int32_t>{2});
            write_vec(out, std::vector<std::int32_t>{0});
            write_vec(out, std::vector<float>{2.0f});
        }

        // 3. keypoint_mapping.bin (keypoint 0 = 0.5 * vertex 0 + 0.5 * joint 1)
        {
            std::ofstream out(dir / "keypoint_mapping.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                static_cast<std::uint32_t>(sam3d::kMhrKeypointCount),
                static_cast<std::uint32_t>(sam3d::kMhrVertexCount + sam3d::kMhrJointCount),
                2u
            });
            struct Entry { std::int32_t r; std::int32_t c; float v; };
            std::vector<Entry> entries{
                {0, 0, 0.5f},
                {0, static_cast<std::int32_t>(sam3d::kMhrVertexCount + 1), 0.5f}
            };
            write_vec(out, entries);
        }

        // 4. hand_runtime.bin
        {
            std::ofstream out(dir / "hand_runtime.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                sam3d::kHandRuntimeMagic,
                sam3d::kHandRuntimeVersion,
                static_cast<std::uint32_t>(sam3d::kMhrJointCount),
                static_cast<std::uint32_t>(sam3d::kMhrNonhandParamCount)
            });
            write_vec(out, std::vector<float>(sam3d::kMhrJointCount * 9, 0.0f));
            write_vec(out, std::vector<float>(3, 0.0f));
            write_vec(out, std::vector<float>(3, 0.0f));
            write_vec(out, std::vector<float>(9, 0.0f));
            std::vector<std::int32_t> nonhand(sam3d::kMhrNonhandParamCount);
            std::iota(nonhand.begin(), nonhand.end(), 0);
            write_vec(out, nonhand);
        }
    }
}

int main(int argc, char** argv)
{
    const auto temp_dir =
        std::filesystem::temp_directory_path() / "sam3d_mhr_runtime_test";

    try
    {
        std::filesystem::remove_all(temp_dir);
        write_synthetic_bundle(temp_dir, false);

        const auto model = sam3d::MhrModel::from_directory(temp_dir);

        std::vector<float> id(sam3d::kMhrShapeCoeffCount, 0.0f);
        id[0] = 1.0f;

        std::vector<float> params(sam3d::kMhrModelParamCount, 0.0f);
        params[0] = 2.0f;                  // joint 1 tx += 2 -> total 12
        params[1] = 1.57079632679f;        // joint 2 rx = pi/2 -> sin(rx) = 1

        std::vector<float> expr(sam3d::kMhrFaceCoeffCount, 0.0f);
        expr[0] = 1.0f;

        const auto no_corr = model.forward(id, params, expr, false);
        // vertex 0: base (1,2,3) + shape (5,0,0) + face (0,3,0) + joint 1 tx (12,0,0) = (18,5,3)
        expect_close(no_corr.vertices[0], 18.0f, "no_corr vertex0 x");
        expect_close(no_corr.vertices[1], 5.0f, "no_corr vertex0 y");
        expect_close(no_corr.vertices[2], 3.0f, "no_corr vertex0 z");

        const auto with_corr = model.forward(id, params, expr, true);
        // corrective adds 2 * (2 * sin(pi/2)) = 4.0 to vertex 0 z -> 7.0
        expect_close(with_corr.vertices[0], 18.0f, "with_corr vertex0 x");
        expect_close(with_corr.vertices[1], 5.0f, "with_corr vertex0 y");
        expect_close(with_corr.vertices[2], 7.0f, "with_corr vertex0 z");

        // joint 1 coord = (12, 0, 0), keypoint 0 = 0.5*(18,5,7) + 0.5*(12,0,0) = (15, 2.5, 3.5)
        expect_close(with_corr.joint_coords[1 * 3 + 0], 12.0f, "joint 1 x");
        expect_close(with_corr.keypoints[0], 15.0f, "kp0 x");
        expect_close(with_corr.keypoints[1], 2.5f, "kp0 y");
        expect_close(with_corr.keypoints[2], 3.5f, "kp0 z");

        // camera_space converts cm -> m and flips Y, Z
        const auto cam = with_corr.camera_space();
        expect_close(cam.vertices[0], 0.18f, "cam vertex0 x");
        expect_close(cam.vertices[1], -0.05f, "cam vertex0 y");
        expect_close(cam.vertices[2], -0.07f, "cam vertex0 z");
        expect_close(cam.keypoints[0], 0.15f, "cam kp0 x");
        expect_close(cam.keypoints[1], -0.025f, "cam kp0 y");
        expect_close(cam.keypoints[2], -0.035f, "cam kp0 z");

        // NaN rejection
        auto bad_id = id;
        bad_id[0] = std::numeric_limits<float>::quiet_NaN();
        expect_failure([&] { (void)model.forward(bad_id, params, expr); }, "NaN input");

        // Corrupt magic rejection
        write_synthetic_bundle(temp_dir, true);
        expect_failure([&] { (void)sam3d::MhrModel::from_directory(temp_dir); }, "bad LBS magic");

        std::filesystem::remove_all(temp_dir);

        if (argc == 2)
        {
            const auto real_model = sam3d::MhrModel::from_directory(argv[1]);
            const std::vector<float> z_id(sam3d::kMhrShapeCoeffCount, 0.0f);
            const std::vector<float> z_p(sam3d::kMhrModelParamCount, 0.0f);
            const std::vector<float> z_e(sam3d::kMhrFaceCoeffCount, 0.0f);
            const auto real_out = real_model.forward(z_id, z_p, z_e);
            if (real_out.vertices.size() != sam3d::kMhrVertexCount * 3)
                throw std::runtime_error("Unexpected real MHR vertex count");
        }

        const auto obj_path = std::filesystem::temp_directory_path() / "sam3d_mhr_test.obj";
        {
            const auto real_check = sam3d::MhrModel::from_directory;
            (void)real_check;
        }
        {
            write_synthetic_bundle(temp_dir, false);
            const auto obj_model = sam3d::MhrModel::from_directory(temp_dir);
            const auto obj_out = obj_model.forward(id, params, expr, true).camera_space();
            sam3d::export_mhr_obj(
                obj_path,
                obj_out.vertices,
                obj_out.joint_coords,
                obj_model.joint_parents()
            );
            std::ifstream obj_in(obj_path);
            std::string line;
            std::size_t v_count = 0;
            std::size_t l_count = 0;
            while (std::getline(obj_in, line))
            {
                if (line.rfind("v ", 0) == 0) ++v_count;
                if (line.rfind("l ", 0) == 0) ++l_count;
            }
            std::filesystem::remove(obj_path);
            std::filesystem::remove_all(temp_dir);
            if (v_count != sam3d::kMhrVertexCount + sam3d::kMhrJointCount || l_count == 0)
                throw std::runtime_error("Unexpected OBJ vertex or edge count");
        }

        std::cout << "MHR runtime tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::filesystem::remove_all(temp_dir);
        std::cerr << "MHR runtime test failed: " << error.what() << std::endl;
        return 1;
    }
}
