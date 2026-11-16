#pragma once

#include "sam3d/mhr_runtime.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace sam3d
{
    inline constexpr std::size_t kRawMhrParamCount = 519;
    inline constexpr std::size_t kRawCameraCount = 3;
    inline constexpr std::size_t kBodyContPoseCount = 260;
    inline constexpr std::size_t kBodyPoseCount = 133;
    inline constexpr std::size_t kHandContPoseCount = 54;
    inline constexpr std::size_t kHandPoseSingleCount = 27;
    inline constexpr std::size_t kHandPoseCount = 108;
    inline constexpr std::size_t kScaleParamCount = 28;
    inline constexpr std::size_t kPoseRawCount = 266;
    inline constexpr std::size_t kPreviousEstimateCount = 522;

    struct DecodedMhrOutput
    {
        std::size_t batch_size = 0;
        std::vector<float> raw_mhr_parameters;  // [B, 519]
        std::vector<float> pred_pose_raw;       // [B, 266]
        std::vector<float> pred_cam;            // [B, 3]
        std::vector<float> global_rot;          // [B, 3]
        std::vector<float> body_pose;           // [B, 133]
        std::vector<float> shape;               // [B, 45]
        std::vector<float> scale;               // [B, 28]
        std::vector<float> hand;                // [B, 108]
        std::vector<float> face;                // [B, 72]
        std::vector<float> face_coeffs;         // [B, 72] named MHR channels (never fed to forward)
        std::vector<float> pred_keypoints_3d;   // [B, 70, 3]
        std::vector<float> pred_vertices;       // [B, 18439, 3]
        std::vector<float> pred_joint_coords;   // [B, 127, 3]
        std::vector<float> joint_global_rots;   // [B, 127, 3, 3]
        std::vector<float> mhr_model_params;    // [B, 204]
    };

    struct ModelParameterBuildResult
    {
        std::vector<float> parameters;          // [B, 204]
        std::vector<float> effective_rotation;  // [B, 3]
    };

    // The 72 MHR facial expression names, index-aligned with face_coeffs.
    std::span<const char* const> face_expression_names() noexcept;

    std::vector<float> compact_cont_to_body(std::span<const float> continuous);

    std::vector<float> compact_cont_to_hand(std::span<const float> continuous);

    ModelParameterBuildResult build_mhr_model_parameters(
        const MhrModel& model,
        std::span<const float> global_rotation,
        std::span<const float> body_pose,
        std::span<const float> hand_pose,
        std::span<const float> scale,
        bool hand_model = false
    );

    // keypoints_only: fill pred_keypoints_3d (and all parameter fields) but skip the mesh,
    // joint coordinates and joint rotations (those fields stay empty). Used for intermediate
    // decoder layers that only feed keypoints back into the keypoint updater.
    DecodedMhrOutput decode_raw_mhr(
        const MhrModel& model,
        std::span<const float> raw_mhr_parameters,
        std::span<const float> raw_camera,
        bool hand_model = false,
        bool keypoints_only = false
    );

    std::vector<float> previous_estimate(const DecodedMhrOutput& output);

    std::vector<float> fused_local_wrist(
        std::span<const float> predicted_global,
        std::span<const float> wrist_zero
    );
}
