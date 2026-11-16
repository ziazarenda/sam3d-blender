#include "sam3d/mhr_params.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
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

    void expect_close(float a, float b, const char* label)
    {
        if (std::abs(a - b) > 1e-4f)
        {
            throw std::runtime_error(
                std::string(label) + ": expected " + std::to_string(b) +
                ", got " + std::to_string(a)
            );
        }
    }

    void write_minimal_bundle(const std::filesystem::path& dir)
    {
        std::filesystem::create_directories(dir);
        {
            std::ofstream out(dir / "body_model.lbs", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                sam3d::kLbsMagic, sam3d::kLbsVersion,
                sam3d::kMhrJointCount, sam3d::kMhrSkinEntryCount,
                sam3d::kMhrVertexCount, sam3d::kMhrShapeCoeffCount,
                sam3d::kMhrFaceCoeffCount, sam3d::kMhrParameterColumnCount
            });
            write_vec(out, std::vector<float>(
                sam3d::kMhrJointCount * 7 * sam3d::kMhrParameterColumnCount, 0.0f
            ));
            write_vec(out, std::vector<float>(sam3d::kMhrJointCount * 3, 0.0f));
            std::vector<float> prerot(sam3d::kMhrJointCount * 4, 0.0f);
            for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
                prerot[j * 4 + 3] = 1.0f;
            write_vec(out, prerot);
            std::vector<std::int32_t> parents(sam3d::kMhrJointCount, 0);
            parents[0] = -1;
            write_vec(out, parents);
            std::vector<float> inv_bind(sam3d::kMhrJointCount * 8, 0.0f);
            for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
            {
                inv_bind[j * 8 + 6] = 1.0f;
                inv_bind[j * 8 + 7] = 1.0f;
            }
            write_vec(out, inv_bind);
            write_vec(out, std::vector<std::int32_t>(sam3d::kMhrSkinEntryCount, 0));
            write_vec(out, std::vector<float>(sam3d::kMhrSkinEntryCount, 0.0f));
            write_vec(out, std::vector<std::int32_t>(sam3d::kMhrSkinEntryCount, 0));
            write_vec(out, std::vector<float>(sam3d::kMhrVertexCount * 3, 0.0f));
            write_vec(out, std::vector<float>(
                sam3d::kMhrShapeCoeffCount * sam3d::kMhrVertexCount * 3, 0.0f
            ));
            write_vec(out, std::vector<float>(
                sam3d::kMhrFaceCoeffCount * sam3d::kMhrVertexCount * 3, 0.0f
            ));

            std::vector<float> scale_mean(68, 0.0f);
            scale_mean[0] = 1.5f;
            write_vec(out, scale_mean);
            std::vector<float> scale_comp(28 * 68, 0.0f);
            scale_comp[0] = 2.0f;
            write_vec(out, scale_comp);

            write_vec(out, std::vector<float>(54, 0.0f));
            write_vec(out, std::vector<float>(54 * 54, 0.0f));

            std::vector<std::int32_t> left_idx(27);
            std::vector<std::int32_t> right_idx(27);
            std::iota(left_idx.begin(), left_idx.end(), 62);
            std::iota(right_idx.begin(), right_idx.end(), 89);
            write_vec(out, left_idx);
            write_vec(out, right_idx);
        }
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
                0, 0
            });
        }
        {
            std::ofstream out(dir / "keypoint_mapping.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                static_cast<std::uint32_t>(sam3d::kMhrKeypointCount),
                static_cast<std::uint32_t>(sam3d::kMhrVertexCount + sam3d::kMhrJointCount),
                0u
            });
        }
        {
            std::ofstream out(dir / "hand_runtime.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                sam3d::kHandRuntimeMagic, sam3d::kHandRuntimeVersion,
                static_cast<std::uint32_t>(sam3d::kMhrJointCount),
                static_cast<std::uint32_t>(sam3d::kMhrNonhandParamCount)
            });
            write_vec(out, std::vector<float>(sam3d::kMhrJointCount * 9, 0.0f));
            write_vec(out, std::vector<float>(3, 0.0f));
            write_vec(out, std::vector<float>(3, 0.0f));
            write_vec(out, std::vector<float>{
                1, 0, 0, 0, 1, 0, 0, 0, 1
            });
            std::vector<std::int32_t> nonhand(sam3d::kMhrNonhandParamCount);
            std::iota(nonhand.begin(), nonhand.end(), 0);
            write_vec(out, nonhand);
        }
    }
}

int main()
{
    const auto temp_dir =
        std::filesystem::temp_directory_path() / "sam3d_mhr_params_test";

    try
    {
        std::filesystem::remove_all(temp_dir);
        write_minimal_bundle(temp_dir);
        const auto model = sam3d::MhrModel::from_directory(temp_dir);

        // 1. compact_cont_to_body: identity 6D + 1-DOF sin=1,cos=0 -> pi/2 + translation
        std::vector<float> body_cont(sam3d::kBodyContPoseCount, 0.0f);
        for (std::size_t j = 0; j < 23; ++j)
        {
            body_cont[j * 6 + 0] = 1.0f;
            body_cont[j * 6 + 4] = 1.0f;
        }
        // 1-DOF #0 -> BODY_1DOF_INDICES[0] == 1
        body_cont[23 * 6 + 0] = 1.0f;
        body_cont[23 * 6 + 1] = 0.0f;
        // 1-DOF #26 -> BODY_1DOF_INDICES[26] == 62 (zeroed by BODY_HAND_INDICES!)
        body_cont[23 * 6 + 26 * 2 + 0] = 1.0f;
        body_cont[23 * 6 + 26 * 2 + 1] = 0.0f;
        // Translations at [124..129]
        body_cont[23 * 6 + 58 * 2 + 0] = 7.5f;

        const auto body_pose = sam3d::compact_cont_to_body(body_cont);
        if (body_pose.size() != sam3d::kBodyPoseCount)
            throw std::runtime_error("Unexpected body_pose size");
        expect_close(body_pose[1], 1.5707963f, "1-DOF index 1");
        expect_close(body_pose[62], 0.0f, "BODY_HAND_INDICES zeroing");
        expect_close(body_pose[124], 7.5f, "body translation 124");

        // 2. compact_cont_to_hand: verify 1-DOF angle slot [3] (after 3-DOF block [0..2])
        std::vector<float> hand_cont(sam3d::kHandContPoseCount, 0.0f);
        // Set all 5 3-DOF blocks (first 30 continuous floats if packed, here scattered by HAND_DOFS):
        // Block 0 (3-DOF) at [0..6): identity
        hand_cont[0] = 1.0f; hand_cont[4] = 1.0f;
        // Block 1 (1-DOF) at [6..8): sin=1, cos=0 -> pi/2 at output index 3
        hand_cont[6] = 1.0f; hand_cont[7] = 0.0f;
        const auto hand_pose = sam3d::compact_cont_to_hand(hand_cont);
        if (hand_pose.size() != sam3d::kHandPoseSingleCount)
            throw std::runtime_error("Unexpected hand_pose size");
        expect_close(hand_pose[3], 1.5707963f, "hand 1-DOF index 3");

        // 3. decode_raw_mhr + previous_estimate
        std::vector<float> raw(sam3d::kRawMhrParamCount, 0.0f);
        raw[0] = 1.0f;
        raw[4] = 1.0f;
        raw[266] = 2.0f;   // shape[0]
        raw[311] = 3.0f;   // scale[0] -> actual_scale[0] = 1.5 + 3 * 2.0 = 7.5
        raw[447] = 99.0f;  // raw face slice must be ignored (face output zeroed)
        std::vector<float> raw_cam{1.2f, 0.1f, -0.2f};

        const auto decoded = sam3d::decode_raw_mhr(model, raw, raw_cam, false);
        expect_close(decoded.shape[0], 2.0f, "decoded shape");
        expect_close(decoded.face[0], 0.0f, "decoded face zeroed");
        expect_close(decoded.mhr_model_params[136], 7.5f, "decoded actual_scale[0]");

        const auto prev = sam3d::previous_estimate(decoded);
        if (prev.size() != sam3d::kPreviousEstimateCount)
            throw std::runtime_error("Unexpected previous_estimate size");
        expect_close(prev[266], 2.0f, "prev shape[0]");
        expect_close(prev[519], 1.2f, "prev cam[0]");

        std::filesystem::remove_all(temp_dir);
        std::cout << "MHR params tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::filesystem::remove_all(temp_dir);
        std::cerr << "MHR params test failed: " << error.what() << std::endl;
        return 1;
    }
}
