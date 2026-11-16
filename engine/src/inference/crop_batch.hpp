#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace inference
{
    inline constexpr std::size_t kImageSize = 512;
    inline constexpr std::size_t kBackboneWidth = 384;
    inline constexpr std::size_t kBackboneTrim = 64;
    inline constexpr std::array<float, 3> kImageMean{0.485f, 0.456f, 0.406f};
    inline constexpr std::array<float, 3> kImageStd{0.229f, 0.224f, 0.225f};

    struct CropBatch
    {
        std::size_t batch_size = 0;
        std::vector<float> images;             // [B, 3, 512, 512] NCHW in [0, 1]
        std::vector<float> bbox_center;        // [B, 2]
        std::vector<float> bbox_scale;         // [B, 2]
        std::vector<float> affine;             // [B, 2, 3]
        std::vector<float> original_size;      // [B, 2] (width, height)
        std::vector<float> camera_intrinsics;  // [B, 3, 3]
    };

    struct CameraProjection
    {
        std::vector<float> pred_cam_t;                 // [B, 3]
        std::vector<float> focal_length;               // [B]
        std::vector<float> pred_keypoints_2d;          // [B, K, 2]
        std::vector<float> pred_keypoints_2d_depth;    // [B, K]
        std::vector<float> pred_keypoints_2d_cropped;  // [B, K, 2]
    };

    struct HandBoxes
    {
        std::vector<float> left_xyxy;   // [B, 4]
        std::vector<float> right_xyxy;  // [B, 4]
    };

    std::uint16_t float_to_fp16(float value) noexcept;

    CropBatch prepare_crop_batch(
        std::span<const std::uint8_t> image_rgb,
        std::size_t height,
        std::size_t width,
        std::span<const float> bboxes_xyxy,
        float padding = 1.25f,
        std::optional<std::span<const float>> camera_intrinsics = std::nullopt
    );

    std::vector<std::uint16_t> backbone_input(const CropBatch& batch);
    std::vector<float> ray_condition(const CropBatch& batch);
    std::vector<float> decoder_condition(const CropBatch& batch);

    std::vector<float> full_to_crop(
        const CropBatch& batch,
        std::span<const float> points_xy,
        std::size_t point_count
    );

    std::vector<std::uint8_t> flip_rgb_horizontal(
        std::span<const std::uint8_t> image_rgb,
        std::size_t height,
        std::size_t width
    );

    HandBoxes hand_boxes_from_tokens(
        std::span<const float> normalized_boxes,
        const CropBatch& body_batch
    );

    CameraProjection project_camera(
        std::span<const float> pred_cam,
        std::span<const float> pred_keypoints_3d,
        std::size_t keypoint_count,
        const CropBatch& batch,
        float default_scale_factor = 1.0f
    );
}
