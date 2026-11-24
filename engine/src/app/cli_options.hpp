#pragma once

#include "inference/ort_backend.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace app
{
    enum class Command
    {
        None,
        Help,
        Providers,
        Verify,
        Infer,
        Face,
        Worker
    };

    struct Options
    {
        Command command = Command::None;

        // Model bundle and manifest (SAM 3D Body ViT-H).
        std::filesystem::path bundle_root;
        std::filesystem::path manifest_path;

        // Input image.
        std::filesystem::path image_path;

        // Person boxes (pixels).  Empty means "run the detector".
        std::vector<float> bboxes;

        // Person detector.
        bool use_detector = false;
        std::filesystem::path detector_manifest{"models/detectors/manifest.json"};
        float detector_score = 0.35f;
        float detector_nms = 0.45f;
        std::size_t max_people = 16;

        // Model behaviour.
        bool include_hands = false;
        bool mask_offscreen = false;
        bool verify_integrity = true;
        bool strict_provider = false;
        bool full_bundle = false;

        // Face pipeline.
        bool run_face = false;
        std::filesystem::path face_models{"models/face-landmarker"};
        float face_min_confidence = 0.5f;
        bool include_landmarks = false;

        // Outputs.
        std::filesystem::path out_path;
        std::filesystem::path makehuman_out_path;
        std::filesystem::path mhr_obj_path;

        // Execution.
        inference::ExecutionProvider provider = inference::ExecutionProvider::CPU;
        int device_id = 0;
        int threads = 0;
        bool profile = false;
    };

    // Parses argv into `options`.  Throws std::runtime_error on bad input.
    Options parse_options(int argc, char** argv);

    void print_usage();
}
