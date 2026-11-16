#pragma once

#include "sam3d/model_manifest.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace retargeting::makehuman
{
    struct MakeHumanBonePose
    {
        std::string name;
        std::string parent;
        std::array<float, 4> local_quat_wxyz{1.0f, 0.0f, 0.0f, 0.0f};
        std::array<float, 4> world_quat_wxyz{1.0f, 0.0f, 0.0f, 0.0f};
        bool visible = true;
    };

    struct MakeHumanPose
    {
        std::string skeleton_type = "default";
        std::string coordinate_frame = "makehuman_z_up";
        std::array<float, 3> root_translation{0.0f, 0.0f, 0.0f};
        bool offscreen_masked = false;
        std::vector<MakeHumanBonePose> bones;
    };

    struct VisibilityOptions
    {
        bool check_visibility = false;
        bool mask_offscreen = false;
        std::size_t image_width = 0;
        std::size_t image_height = 0;
        float focal_length = 0.0f;
        std::array<float, 3> pred_cam_t{0.0f, 0.0f, 0.0f};
        float margin_px = 0.0f;
    };

    std::vector<bool> compute_mhr_joint_visibility(
        std::span<const float> pred_joint_coords,
        const VisibilityOptions& options
    );

    MakeHumanPose retarget_mhr_to_makehuman_default(
        std::span<const float> pred_global_rots,
        std::span<const float> pred_joint_coords,
        const sam3d::ModelManifest& manifest,
        bool include_hands = false,
        const VisibilityOptions& visibility = {}
    );

    nlohmann::json to_mpfb_pose_json(const MakeHumanPose& pose);
}
