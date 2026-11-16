#include "retargeting/makehuman/default_rig_retargeter.hpp"
#include "sam3d/mhr_runtime.hpp"
#include "sam3d/model_manifest.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    void expect_quat_close(
        const std::array<float, 4>& q,
        const std::array<float, 4>& expected,
        const char* label
    )
    {
        // Account for q == -q sign equivalence
        const float dot =
            q[0] * expected[0] + q[1] * expected[1] +
            q[2] * expected[2] + q[3] * expected[3];
        if (std::abs(dot) < 0.9999f)
        {
            throw std::runtime_error(
                std::string(label) + ": quaternion mismatch"
            );
        }
    }

    const retargeting::makehuman::MakeHumanBonePose& find_bone(
        const retargeting::makehuman::MakeHumanPose& pose,
        const std::string& name
    )
    {
        for (const auto& b : pose.bones)
        {
            if (b.name == name)
                return b;
        }
        throw std::runtime_error("Missing retargeted bone: " + name);
    }

    std::array<float, 9> mat3_mul(
        const std::array<float, 9>& a,
        const std::array<float, 9>& b
    )
    {
        std::array<float, 9> out{};
        for (std::size_t r = 0; r < 3; ++r)
            for (std::size_t c = 0; c < 3; ++c)
                out[r * 3 + c] =
                    a[r * 3 + 0] * b[0 * 3 + c] +
                    a[r * 3 + 1] * b[1 * 3 + c] +
                    a[r * 3 + 2] * b[2 * 3 + c];
        return out;
    }
}

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "Usage: makehuman_retarget_test <manifest.json>" << std::endl;
        return 2;
    }

    // The manifest ships with the SAM 3D Body ViT-H bundle, which is a large
    // optional download.  Skip the test when it is not present instead of
    // failing the whole suite.
    if (!std::filesystem::exists(argv[1]))
    {
        std::cout << "Skipping makehuman retarget test: "
                  << argv[1] << " is missing "
                  << "(run `pixi run download-body` to enable it)" << std::endl;
        return 0;
    }

    try
    {
        const auto manifest = sam3d::load_model_manifest(argv[1]);

        std::vector<float> global_rots(sam3d::kMhrJointCount * 9, 0.0f);
        for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
        {
            const auto& neutral = manifest.neutral_rotations.at(static_cast<int>(j));
            for (std::size_t k = 0; k < 9; ++k)
                global_rots[j * 9 + k] = neutral[k];
        }
        std::vector<float> joint_coords(sam3d::kMhrJointCount * 3, 0.0f);

        // 1. Neutral pose -> every MakeHuman bone must have identity local and world rotation
        const auto neutral_pose = retargeting::makehuman::retarget_mhr_to_makehuman_default(
            global_rots, joint_coords, manifest
        );
        if (neutral_pose.bones.size() != 38)
            throw std::runtime_error("Expected 38 MakeHuman default body bones");

        for (const auto& bone : neutral_pose.bones)
        {
            expect_quat_close(bone.local_quat_wxyz, {1.0f, 0.0f, 0.0f, 0.0f}, bone.name.c_str());
            expect_quat_close(bone.world_quat_wxyz, {1.0f, 0.0f, 0.0f, 0.0f}, bone.name.c_str());
        }

        // 2. +90 deg world rotation around MHR +X on l_uparm (joint 75)
        //    -> MakeHuman upperarm01.L rotates +90 deg around +X; upperarm02.L local remains identity
        const std::array<float, 9> rx90{
            1.0f,  0.0f,  0.0f,
            0.0f,  0.0f, -1.0f,
            0.0f,  1.0f,  0.0f
        };
        const auto rot_arm = mat3_mul(rx90, manifest.neutral_rotations.at(75));
        for (std::size_t k = 0; k < 9; ++k)
            global_rots[75 * 9 + k] = rot_arm[k];

        // 3. +90 deg world rotation around MHR +Y (up) on c_head (joint 113)
        //    -> MakeHuman head rotates +90 deg around +Z (up)
        const std::array<float, 9> ry90{
             0.0f, 0.0f, 1.0f,
             0.0f, 1.0f, 0.0f,
            -1.0f, 0.0f, 0.0f
        };
        const auto rot_head = mat3_mul(ry90, manifest.neutral_rotations.at(113));
        for (std::size_t k = 0; k < 9; ++k)
            global_rots[113 * 9 + k] = rot_head[k];

        const auto posed = retargeting::makehuman::retarget_mhr_to_makehuman_default(
            global_rots, joint_coords, manifest
        );

        constexpr float kSin45 = 0.70710678f;
        expect_quat_close(
            find_bone(posed, "upperarm01.L").local_quat_wxyz,
            {kSin45, kSin45, 0.0f, 0.0f},
            "upperarm01.L local"
        );
        expect_quat_close(
            find_bone(posed, "upperarm02.L").local_quat_wxyz,
            {1.0f, 0.0f, 0.0f, 0.0f},
            "upperarm02.L local"
        );
        expect_quat_close(
            find_bone(posed, "head").local_quat_wxyz,
            {kSin45, 0.0f, 0.0f, kSin45},
            "head local"
        );

        const auto json_pose = retargeting::makehuman::to_mpfb_pose_json(posed);
        if (json_pose.at("skeleton_type") != "default" ||
            json_pose.at("bone_rotations").size() != 38)
        {
            throw std::runtime_error("Unexpected MPFB pose JSON structure");
        }

        // 4. Full-hand retargeting: neutral -> 76 bones identity; rotating l_index1 (92) by +90 deg X
        std::vector<float> full_rots(sam3d::kMhrJointCount * 9, 0.0f);
        for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
        {
            const auto& neutral = manifest.neutral_rotations.at(static_cast<int>(j));
            for (std::size_t k = 0; k < 9; ++k)
                full_rots[j * 9 + k] = neutral[k];
        }
        const auto neutral_hands = retargeting::makehuman::retarget_mhr_to_makehuman_default(
            full_rots, joint_coords, manifest, true
        );
        if (neutral_hands.bones.size() != 76)
            throw std::runtime_error("Expected 76 MakeHuman default body+hand bones");
        for (const auto& bone : neutral_hands.bones)
        {
            expect_quat_close(bone.local_quat_wxyz, {1.0f, 0.0f, 0.0f, 0.0f}, bone.name.c_str());
            expect_quat_close(bone.world_quat_wxyz, {1.0f, 0.0f, 0.0f, 0.0f}, bone.name.c_str());
        }

        const auto rot_idx = mat3_mul(rx90, manifest.neutral_rotations.at(92));
        for (std::size_t k = 0; k < 9; ++k)
            full_rots[92 * 9 + k] = rot_idx[k];
        const auto posed_hands = retargeting::makehuman::retarget_mhr_to_makehuman_default(
            full_rots, joint_coords, manifest, true
        );
        expect_quat_close(
            find_bone(posed_hands, "finger2-1.L").local_quat_wxyz,
            {kSin45, kSin45, 0.0f, 0.0f},
            "finger2-1.L local"
        );
        expect_quat_close(
            find_bone(posed_hands, "finger2-2.L").local_quat_wxyz,
            {kSin45, -kSin45, 0.0f, 0.0f},
            "finger2-2.L compensating local"
        );

        const auto rot_idx2 = mat3_mul(rx90, manifest.neutral_rotations.at(93));
        for (std::size_t k = 0; k < 9; ++k)
            full_rots[93 * 9 + k] = rot_idx2[k];
        const auto posed_rigid = retargeting::makehuman::retarget_mhr_to_makehuman_default(
            full_rots, joint_coords, manifest, true
        );
        expect_quat_close(
            find_bone(posed_rigid, "finger2-2.L").local_quat_wxyz,
            {1.0f, 0.0f, 0.0f, 0.0f},
            "finger2-2.L rigid local"
        );

        // 5. Half-body visibility masking: lower legs below frame -> local rotations reset to identity
        std::vector<float> half_rots(sam3d::kMhrJointCount * 9, 0.0f);
        for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
        {
            const auto& neutral = manifest.neutral_rotations.at(static_cast<int>(j));
            for (std::size_t k = 0; k < 9; ++k)
                half_rots[j * 9 + k] = neutral[k];
        }
        const auto rot_leg = mat3_mul(rx90, manifest.neutral_rotations.at(3));
        const auto rot_half_arm = mat3_mul(rx90, manifest.neutral_rotations.at(75));
        for (std::size_t k = 0; k < 9; ++k)
        {
            half_rots[3 * 9 + k] = rot_leg[k];
            half_rots[75 * 9 + k] = rot_half_arm[k];
        }

        std::vector<float> half_jc(sam3d::kMhrJointCount * 3, 0.0f);
        for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
            half_jc[j * 3 + 1] = -0.2f;
        half_jc[3 * 3 + 1] = 1.5f;   // l_lowleg offscreen
        half_jc[4 * 3 + 1] = 1.8f;   // l_foot offscreen
        half_jc[8 * 3 + 1] = 1.9f;   // l_ball offscreen

        retargeting::makehuman::VisibilityOptions vis;
        vis.check_visibility = true;
        vis.mask_offscreen = true;
        vis.image_width = 1000;
        vis.image_height = 1000;
        vis.focal_length = 1000.0f;
        vis.pred_cam_t = {0.0f, 0.0f, 2.0f};

        const auto half_pose = retargeting::makehuman::retarget_mhr_to_makehuman_default(
            half_rots, half_jc, manifest, false, vis
        );
        if (!half_pose.offscreen_masked)
            throw std::runtime_error("Expected offscreen_masked == true");
        if (!find_bone(half_pose, "upperarm01.L").visible)
            throw std::runtime_error("Expected upperarm01.L to be visible");
        expect_quat_close(
            find_bone(half_pose, "upperarm01.L").local_quat_wxyz,
            {kSin45, kSin45, 0.0f, 0.0f},
            "visible upperarm01.L kept rotation"
        );
        if (find_bone(half_pose, "lowerleg01.L").visible)
            throw std::runtime_error("Expected lowerleg01.L to be offscreen");
        expect_quat_close(
            find_bone(half_pose, "lowerleg01.L").local_quat_wxyz,
            {1.0f, 0.0f, 0.0f, 0.0f},
            "masked lowerleg01.L reset to identity"
        );

        std::cout << "MakeHuman retarget tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "MakeHuman retarget test failed: " << error.what() << std::endl;
        return 1;
    }
}
