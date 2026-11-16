#include "face/face_constants.hpp"
#include "face/face_pipeline.hpp"
#include "inference/image_io.hpp"
#include "inference/ort_backend.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace
{
    struct Options
    {
        std::filesystem::path face_image;
        std::filesystem::path face_models{"models/face-landmarker"};
        std::filesystem::path output;
        inference::ExecutionProvider provider = inference::ExecutionProvider::CPU;
        bool list_providers = false;
        bool show_landmarks = false;
        float min_confidence = 0.5f;
    };

    void print_usage()
    {
        std::cout
            << "sam3d-cli | SAM 3D Body + Face engine\n"
            << "\n"
            << "usage:\n"
            << "  sam3d-cli --providers\n"
            << "  sam3d-cli --face <image> [--face-models <dir>] [--provider cpu|cuda]\n"
            << "               [--out <file.json>] [--landmarks] [--min-confidence <f>]\n"
            << "\n"
            << "notes:\n"
            << "  --face runs the MediaPipe compatible face pipeline: BlazeFace short range\n"
            << "  detection, Face Mesh V2 landmarks and the 52 ARKit blendshape scores.\n"
            << "  The JSON payload contains the detection, the 478 landmarks in image\n"
            << "  pixel coordinates and the blendshape coefficients.\n";
    }

    inference::ExecutionProvider parse_provider(const std::string& value)
    {
        if (value == "cuda")
            return inference::ExecutionProvider::CUDA;
        if (value == "coreml")
            return inference::ExecutionProvider::CoreML;
        if (value == "rocm")
            return inference::ExecutionProvider::ROCm;
        if (value == "directml")
            return inference::ExecutionProvider::DirectML;
        return inference::ExecutionProvider::CPU;
    }

    int run_face(const Options& options)
    {
        const inference::RgbImage image = inference::load_image(options.face_image);
        if (image.width == 0 || image.height == 0)
        {
            std::cerr << "Failed to load image: " << options.face_image << "\n";
            return 1;
        }

        face::FacePipelineConfig config;
        config.preferred_provider = options.provider;
        config.min_detection_confidence = options.min_confidence;

        const face::FacePipeline pipeline = face::FacePipeline::load(options.face_models, config);
        const auto results = pipeline.process(image.pixels, image.height, image.width);

        nlohmann::json payload;
        payload["image"] = options.face_image.string();
        payload["width"] = image.width;
        payload["height"] = image.height;
        payload["provider"] = inference::provider_name(pipeline.active_provider());
        payload["faces"] = nlohmann::json::array();

        for (const face::FaceResult& result : results)
        {
            nlohmann::json entry;
            entry["score"] = result.detection.score;
            entry["presence"] = result.presence;
            entry["bbox"] = nlohmann::json::array({
                result.detection.x,
                result.detection.y,
                result.detection.width,
                result.detection.height});

            nlohmann::json blendshapes = nlohmann::json::object();
            for (std::size_t i = 0; i < face::kBlendshapeCount; ++i)
                blendshapes[face::kBlendshapeNames[i]] = result.blendshapes[i];
            entry["blendshapes"] = blendshapes;

            nlohmann::json scores = nlohmann::json::array();
            for (const float value : result.blendshapes)
                scores.push_back(value);
            entry["blendshape_scores"] = scores;

            if (options.show_landmarks)
            {
                nlohmann::json landmarks = nlohmann::json::array();
                for (std::size_t i = 0; i < face::kFaceLandmarkCount; ++i)
                {
                    landmarks.push_back(nlohmann::json::array({
                        result.landmarks[i * 3 + 0],
                        result.landmarks[i * 3 + 1],
                        result.landmarks[i * 3 + 2]}));
                }
                entry["landmarks"] = landmarks;
            }

            payload["faces"].push_back(std::move(entry));
        }

        const std::string text = payload.dump(2);
        if (options.output.empty())
        {
            std::cout << text << "\n";
        }
        else
        {
            std::ofstream stream(options.output);
            if (!stream)
            {
                std::cerr << "Failed to open output file: " << options.output << "\n";
                return 1;
            }
            stream << text << "\n";
        }

        return results.empty() ? 2 : 0;
    }
}

int main(int argc, char** argv)
{
    Options options;
    bool have_face = false;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];

        const auto next = [&](const char* name) -> std::string
        {
            if (i + 1 >= argc)
                throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };

        try
        {
            if (arg == "--providers")
            {
                options.list_providers = true;
            }
            else if (arg == "--face")
            {
                options.face_image = next("--face");
                have_face = true;
            }
            else if (arg == "--face-models")
            {
                options.face_models = next("--face-models");
            }
            else if (arg == "--out")
            {
                options.output = next("--out");
            }
            else if (arg == "--provider")
            {
                options.provider = parse_provider(next("--provider"));
            }
            else if (arg == "--min-confidence")
            {
                options.min_confidence = std::stof(next("--min-confidence"));
            }
            else if (arg == "--landmarks")
            {
                options.show_landmarks = true;
            }
            else if (arg == "--help" || arg == "-h")
            {
                print_usage();
                return 0;
            }
            else
            {
                std::cerr << "Unknown argument: " << arg << "\n";
                print_usage();
                return 1;
            }
        }
        catch (const std::exception& error)
        {
            std::cerr << error.what() << "\n";
            return 1;
        }
    }

    if (options.list_providers)
    {
        std::cout << "sam3d-cli | ONNX Runtime " << Ort::GetVersionString() << "\n";
        for (const auto& provider : Ort::GetAvailableProviders())
            std::cout << "  - " << provider << "\n";
        return 0;
    }

    if (!have_face)
    {
        print_usage();
        return 0;
    }

    try
    {
        return run_face(options);
    }
    catch (const std::exception& error)
    {
        std::cerr << "sam3d-cli failed: " << error.what() << "\n";
        return 1;
    }
}
