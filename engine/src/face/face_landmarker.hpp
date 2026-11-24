#pragma once

#include "face/face_constants.hpp"
#include "inference/ort_backend.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace face
{
    // Raw output of the face landmark model for a single cropped face.
    struct FaceLandmarkResult
    {
        // 478 * 3 floats: x, y in [0, 1] of the 256x256 crop, z in the same
        // unit as x scaled by the crop width.
        std::vector<float> xyz;
        float presence = 0.0f;  // sigmoid of the face-presence logit
    };

    struct FaceModelConfig
    {
        inference::ExecutionProvider preferred_provider = inference::ExecutionProvider::CPU;
        bool allow_cpu_fallback = true;
        inference::BackendConfig backend_config{};
        std::uint64_t expected_bytes = 0;
        std::string expected_sha256;
    };

    // MediaPipe Face Mesh V2 landmark model (256x256 input, 478 landmarks).
    class FaceLandmarkDetector
    {
    public:
        static FaceLandmarkDetector load(
            const std::filesystem::path& model_path,
            const FaceModelConfig& config = {}
        );

        // `crop_rgb` must hold kFaceLandmarkInputSize * kFaceLandmarkInputSize * 3 bytes.
        FaceLandmarkResult detect(std::span<const std::uint8_t> crop_rgb) const;

        inference::ExecutionProvider active_provider() const noexcept { return active_provider_; }
        bool fell_back_to_cpu() const noexcept { return fell_back_to_cpu_; }
        const std::string& fallback_reason() const noexcept { return fallback_reason_; }

    private:
        FaceModelConfig config_;
        std::unique_ptr<inference::InferenceBackend> backend_;
        inference::ExecutionProvider active_provider_ = inference::ExecutionProvider::CPU;
        bool fell_back_to_cpu_ = false;
        std::string fallback_reason_;
        mutable Ort::Session session_;
        std::string input_name_;
        std::string landmarks_name_;
        std::string presence_name_;
        // Reused across detect() calls: the normalized 256x256 input buffer.
        mutable std::vector<float> input_scratch_;

        FaceLandmarkDetector(
            FaceModelConfig config,
            inference::BackendSelection selection,
            Ort::Session session,
            std::string input_name,
            std::string landmarks_name,
            std::string presence_name
        );
    };

    // MediaPipe HUND blendshape model (146x2 input, 52 coefficients).
    class FaceBlendshapeModel
    {
    public:
        static FaceBlendshapeModel load(
            const std::filesystem::path& model_path,
            const FaceModelConfig& config = {}
        );

        // `landmarks_xyz` holds 478 * 3 floats in image pixel coordinates.
        std::array<float, kBlendshapeCount> evaluate(
            std::span<const float> landmarks_xyz
        ) const;

        inference::ExecutionProvider active_provider() const noexcept { return active_provider_; }
        bool fell_back_to_cpu() const noexcept { return fell_back_to_cpu_; }
        const std::string& fallback_reason() const noexcept { return fallback_reason_; }

    private:
        FaceModelConfig config_;
        std::unique_ptr<inference::InferenceBackend> backend_;
        inference::ExecutionProvider active_provider_ = inference::ExecutionProvider::CPU;
        bool fell_back_to_cpu_ = false;
        std::string fallback_reason_;
        mutable Ort::Session session_;
        std::string input_name_;
        std::string output_name_;

        FaceBlendshapeModel(
            FaceModelConfig config,
            inference::BackendSelection selection,
            Ort::Session session,
            std::string input_name,
            std::string output_name
        );
    };
}
