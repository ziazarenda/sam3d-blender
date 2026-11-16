#pragma once

#include "face/face_constants.hpp"
#include "face/face_detector.hpp"
#include "face/face_landmarker.hpp"
#include "face/face_resample.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace face
{
    // Everything the Blender addon needs for a single detected face.
    struct FaceResult
    {
        FaceDetection detection{};
        // 478 * 3 floats in image pixel coordinates (x, y, z).
        std::vector<float> landmarks;
        float presence = 0.0f;
        std::array<float, kBlendshapeCount> blendshapes{};
    };

    struct FacePipelineConfig
    {
        inference::ExecutionProvider preferred_provider = inference::ExecutionProvider::CPU;
        bool allow_cpu_fallback = true;
        inference::BackendConfig backend_config{};
        float min_detection_confidence = 0.5f;
        float nms_threshold = 0.3f;
        std::size_t max_faces = 1;
        std::uint64_t expected_detector_bytes = 0;
        std::string expected_detector_sha256;
        std::uint64_t expected_landmark_bytes = 0;
        std::string expected_landmark_sha256;
        std::uint64_t expected_blendshape_bytes = 0;
        std::string expected_blendshape_sha256;
    };

    // The rotated rectangle used as the landmark model RoI.
    struct FaceRoi
    {
        float center_x = 0.0f;  // pixels
        float center_y = 0.0f;
        float width = 0.0f;     // pixels
        float height = 0.0f;    // pixels
        float rotation = 0.0f;  // radians
    };

    // Builds the landmark RoI from a detection (MediaPipe DetectionsToRects +
    // RectTransformation).
    FaceRoi make_face_roi(
        const FaceDetection& detection,
        std::size_t image_height,
        std::size_t image_width
    ) noexcept;

    // Crops a rotated rectangle into a square RGB24 buffer.
    std::vector<std::uint8_t> crop_face_roi(
        std::span<const std::uint8_t> image_rgb,
        std::size_t image_height,
        std::size_t image_width,
        const FaceRoi& roi,
        std::size_t out_size
    );

    // Projects normalized crop coordinates back onto the image.
    void project_face_landmarks(
        const FaceLandmarkResult& crop_landmarks,
        const FaceRoi& roi,
        std::vector<float>& out_xyz
    );

    // End to end MediaPipe compatible face pipeline: BlazeFace detection,
    // Face Mesh landmarks and the 52 ARKit blendshapes.
    class FacePipeline
    {
    public:
        static FacePipeline load(
            const std::filesystem::path& model_dir,
            const FacePipelineConfig& config = {}
        );

        std::vector<FaceResult> process(
            std::span<const std::uint8_t> image_rgb,
            std::size_t height,
            std::size_t width
        ) const;

        inference::ExecutionProvider active_provider() const noexcept { return active_provider_; }
        bool fell_back_to_cpu() const noexcept { return fell_back_to_cpu_; }
        const std::string& fallback_reason() const noexcept { return fallback_reason_; }

    private:
        FacePipelineConfig config_;
        FaceDetector detector_;
        FaceLandmarkDetector landmarker_;
        FaceBlendshapeModel blendshapes_;
        inference::ExecutionProvider active_provider_ = inference::ExecutionProvider::CPU;
        bool fell_back_to_cpu_ = false;
        std::string fallback_reason_;

        FacePipeline(
            FacePipelineConfig config,
            FaceDetector detector,
            FaceLandmarkDetector landmarker,
            FaceBlendshapeModel blendshapes
        );
    };
}
