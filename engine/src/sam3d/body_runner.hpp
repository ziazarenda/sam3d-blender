#pragma once

#include "inference/ort_backend.hpp"
#include "inference/crop_batch.hpp"
#include "sam3d/mhr_params.hpp"
#include "sam3d/mhr_runtime.hpp"
#include "sam3d/model_manifest.hpp"

#include <onnxruntime_cxx_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sam3d
{
    struct BodyRunnerConfig
    {
        inference::ExecutionProvider preferred_provider = inference::ExecutionProvider::CPU;
        bool allow_cpu_fallback = true;
        inference::BackendConfig backend_config{};
        bool verify_integrity = true;
        bool include_hands = false;
    };

    struct BodyRunTimings
    {
        double crop_ms = 0.0;
        double backbone_ms = 0.0;
        double decoder_onnx_ms = 0.0;
        double mhr_forward_ms = 0.0;
        double hand_box_ms = 0.0;
        double hand_branch_ms = 0.0;
        double body_refine_ms = 0.0;
        double final_mhr_ms = 0.0;
        double total_ms = 0.0;
    };

    struct BodyPoseOutput
    {
        std::size_t batch_size = 0;
        std::vector<float> pred_keypoints_3d;      // [B, 70, 3]
        std::vector<float> pred_keypoints_2d;      // [B, 70, 2]
        std::vector<float> pred_cam_t;             // [B, 3]
        std::vector<float> focal_length;           // [B]
        std::vector<float> global_rot;             // [B, 3]
        std::vector<float> scale_params;           // [B, 28]
        std::vector<float> pred_joint_coords;      // [B, 127, 3]
        std::vector<float> pred_global_rots;       // [B, 127, 3, 3]
        std::vector<float> pred_fused_global_rots; // [B, 127, 3, 3] (fused wrist+hand when include_hands)
        std::vector<float> pred_vertices;          // [B, 18439, 3]
        std::vector<float> face_expression;        // [B, 72] named MHR channels
        BodyRunTimings timings{};
    };

    class BodyRunner
    {
    public:
        static BodyRunner load(
            const std::filesystem::path& bundle_root,
            const std::filesystem::path& manifest_path,
            const BodyRunnerConfig& config = {}
        );

        BodyPoseOutput run(
            std::span<const std::uint8_t> image_rgb,
            std::size_t height,
            std::size_t width,
            std::span<const float> bboxes_xyxy,
            std::optional<std::span<const float>> camera_intrinsics = std::nullopt
        );

        const ModelManifest& manifest() const noexcept { return manifest_; }
        const MhrModel& mhr() const noexcept { return mhr_; }
        inference::ExecutionProvider active_provider() const noexcept { return active_provider_; }
        bool fell_back_to_cpu() const noexcept { return fell_back_to_cpu_; }
        const std::string& fallback_reason() const noexcept { return fallback_reason_; }
        bool includes_hands() const noexcept { return include_hands_; }

    private:
        struct TensorData
        {
            std::vector<int64_t> shape;
            std::vector<float> data;
        };

        struct BranchOutput
        {
            DecodedMhrOutput decoded;
            inference::CameraProjection projection;
            TensorData normalized_tokens;
        };

        ModelManifest manifest_;
        MhrModel mhr_;
        std::unique_ptr<inference::InferenceBackend> backend_;
        inference::ExecutionProvider active_provider_ = inference::ExecutionProvider::CPU;
        bool fell_back_to_cpu_ = false;
        std::string fallback_reason_;
        bool include_hands_ = false;

        std::map<std::string, GraphSpec> graph_specs_;
        std::map<std::string, Ort::Session> sessions_;

        BodyRunner(
            ModelManifest manifest,
            MhrModel mhr,
            inference::BackendSelection selection,
            bool include_hands,
            std::map<std::string, GraphSpec> graph_specs,
            std::map<std::string, Ort::Session> sessions
        );

        std::map<std::string, TensorData> run_float_graph(
            const std::string& role,
            const std::map<std::string, const TensorData*>& float_inputs,
            const std::map<std::string, std::pair<std::vector<int64_t>, std::span<const int64_t>>>& int64_inputs = {}
        );

        TensorData run_backbone(const inference::CropBatch& batch);

        BranchOutput run_branch(
            const std::string& branch,
            const TensorData& features,
            const inference::CropBatch& batch,
            const TensorData& prompt_points,
            const std::vector<int64_t>& prompt_labels_shape,
            std::span<const int64_t> prompt_labels,
            const TensorData& prev_est,
            bool use_initial_estimate,
            double* out_onnx_ms = nullptr,
            double* out_mhr_ms = nullptr
        );

        std::tuple<BranchOutput, TensorData> run_initial_branch(
            const std::string& branch,
            const inference::CropBatch& batch,
            double* out_backbone_ms = nullptr,
            double* out_onnx_ms = nullptr,
            double* out_mhr_ms = nullptr
        );

        BodyPoseOutput run_body_only(
            const inference::CropBatch& body_batch,
            double crop_ms
        );

        BodyPoseOutput run_full_hand(
            std::span<const std::uint8_t> image_rgb,
            std::size_t height,
            std::size_t width,
            const inference::CropBatch& body_batch,
            double crop_ms
        );
    };
}
