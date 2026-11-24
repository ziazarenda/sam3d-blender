#pragma once

#include "inference/ort_backend.hpp"

#include <onnxruntime_cxx_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace inference
{
    inline constexpr std::size_t kYoloxInputSize = 640;
    inline constexpr std::size_t kYoloxAnchorCount = 8400;
    inline constexpr std::size_t kYoloxStrideWidth = 85;

    struct PersonDetection
    {
        float x1 = 0.0f;
        float y1 = 0.0f;
        float x2 = 0.0f;
        float y2 = 0.0f;
        float score = 0.0f;
    };

    struct DetectorConfig
    {
        ExecutionProvider preferred_provider = ExecutionProvider::CPU;
        bool allow_cpu_fallback = true;
        BackendConfig backend_config{};
        float score_threshold = 0.35f;
        float nms_threshold = 0.45f;
        std::size_t max_detections = 16;
        int person_class_id = 0;
        std::uint64_t expected_bytes = 0;
        std::string expected_sha256;
    };

    std::vector<PersonDetection> decode_yolox_person_boxes(
        std::span<const float> raw_output,
        float scale,
        std::size_t image_width,
        std::size_t image_height,
        float score_threshold = 0.35f,
        float nms_threshold = 0.45f,
        std::size_t max_detections = 16,
        int person_class_id = 0
    );

    class PersonDetector
    {
    public:
        static PersonDetector load(
            const std::filesystem::path& model_path,
            const DetectorConfig& config = {}
        );

        static PersonDetector load_from_manifest(
            const std::filesystem::path& manifest_path,
            DetectorConfig config = {}
        );

        std::vector<PersonDetection> detect(
            std::span<const std::uint8_t> image_rgb,
            std::size_t height,
            std::size_t width
        );

        ExecutionProvider active_provider() const noexcept { return active_provider_; }
        bool fell_back_to_cpu() const noexcept { return fell_back_to_cpu_; }
        const std::string& fallback_reason() const noexcept { return fallback_reason_; }

    private:
        DetectorConfig config_;
        std::unique_ptr<InferenceBackend> backend_;
        ExecutionProvider active_provider_ = ExecutionProvider::CPU;
        bool fell_back_to_cpu_ = false;
        std::string fallback_reason_;
        Ort::Session session_;
        std::string input_name_;
        std::string output_name_;
        // Reused across detect() calls: the 4.9 MB YOLOX input buffer.
        std::vector<float> yolox_input_;

        PersonDetector(
            DetectorConfig config,
            BackendSelection selection,
            Ort::Session session,
            std::string input_name,
            std::string output_name
        );
    };
}
