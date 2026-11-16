#include "face/face_landmarker.hpp"

#include "face/face_constants.hpp"
#include "sam3d/file_integrity.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace face
{
    namespace
    {
        float sigmoid(float value) noexcept
        {
            if (value >= 0.0f)
            {
                const float z = std::exp(-value);
                return 1.0f / (1.0f + z);
            }
            const float z = std::exp(value);
            return z / (1.0f + z);
        }
    }

    FaceLandmarkDetector::FaceLandmarkDetector(
        FaceModelConfig config,
        inference::BackendSelection selection,
        Ort::Session session,
        std::string input_name,
        std::string landmarks_name,
        std::string presence_name
    )
        : config_(std::move(config))
        , backend_(std::move(selection.backend))
        , active_provider_(selection.active)
        , fell_back_to_cpu_(selection.fell_back_to_cpu)
        , fallback_reason_(std::move(selection.fallback_reason))
        , session_(std::move(session))
        , input_name_(std::move(input_name))
        , landmarks_name_(std::move(landmarks_name))
        , presence_name_(std::move(presence_name))
    {
    }

    FaceLandmarkDetector FaceLandmarkDetector::load(
        const std::filesystem::path& model_path,
        const FaceModelConfig& config
    )
    {
        if (!config.expected_sha256.empty() && config.expected_bytes > 0)
            sam3d::verify_file(model_path, config.expected_bytes, config.expected_sha256);

        auto selection = inference::create_backend_with_fallback(
            config.preferred_provider, config.allow_cpu_fallback
        );

        Ort::Session session{nullptr};
        try
        {
            session = selection.backend->create_session(model_path, config.backend_config);
        }
        catch (const std::exception& error)
        {
            if (selection.active == inference::ExecutionProvider::CPU || !config.allow_cpu_fallback)
                throw;

            selection.backend = inference::create_backend(inference::ExecutionProvider::CPU);
            selection.active = inference::ExecutionProvider::CPU;
            selection.fell_back_to_cpu = true;
            selection.fallback_reason = error.what();
            session = selection.backend->create_session(model_path, config.backend_config);
        }

        Ort::AllocatorWithDefaultOptions alloc;
        std::string in_name = session.GetInputNameAllocated(0, alloc).get();
        std::string lm_name = session.GetOutputNameAllocated(0, alloc).get();
        std::string pr_name = session.GetOutputNameAllocated(1, alloc).get();

        return FaceLandmarkDetector(
            config,
            std::move(selection),
            std::move(session),
            std::move(in_name),
            std::move(lm_name),
            std::move(pr_name)
        );
    }

    FaceLandmarkResult FaceLandmarkDetector::detect(
        std::span<const std::uint8_t> crop_rgb
    ) const
    {
        constexpr std::size_t S = kFaceLandmarkInputSize;
        const std::size_t expected = S * S * 3;
        if (crop_rgb.size() != expected)
            throw std::runtime_error("Face landmark crop must be 256x256 RGB24");

        // The landmark model expects RGB normalized to [0, 1].
        std::vector<float> input(expected);
        for (std::size_t i = 0; i < expected; ++i)
            input[i] = static_cast<float>(crop_rgb[i]) / 255.0f;

        const std::array<int64_t, 4> in_shape{1, static_cast<int64_t>(S), static_cast<int64_t>(S), 3};
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto in_tensor = Ort::Value::CreateTensor<float>(
            mem, input.data(), input.size(), in_shape.data(), in_shape.size()
        );

        const char* in_names[] = {input_name_.c_str()};
        const char* out_names[] = {landmarks_name_.c_str(), presence_name_.c_str()};

        auto outputs = session_.Run(
            Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 2
        );

        const auto lm_info = outputs[0].GetTensorTypeAndShapeInfo();
        const float* lm = outputs[0].GetTensorData<float>();

        FaceLandmarkResult result;
        result.xyz.resize(lm_info.GetElementCount());
        // The model emits coordinates in the 256x256 crop space; normalize
        // them so that x and y are expressed in [0, 1] of the crop.
        const float inv = 1.0f / static_cast<float>(S);
        for (std::size_t i = 0; i < result.xyz.size(); ++i)
            result.xyz[i] = lm[i] * inv;
        result.presence = sigmoid(outputs[1].GetTensorData<float>()[0]);

        return result;
    }

    FaceBlendshapeModel::FaceBlendshapeModel(
        FaceModelConfig config,
        inference::BackendSelection selection,
        Ort::Session session,
        std::string input_name,
        std::string output_name
    )
        : config_(std::move(config))
        , backend_(std::move(selection.backend))
        , active_provider_(selection.active)
        , fell_back_to_cpu_(selection.fell_back_to_cpu)
        , fallback_reason_(std::move(selection.fallback_reason))
        , session_(std::move(session))
        , input_name_(std::move(input_name))
        , output_name_(std::move(output_name))
    {
    }

    FaceBlendshapeModel FaceBlendshapeModel::load(
        const std::filesystem::path& model_path,
        const FaceModelConfig& config
    )
    {
        if (!config.expected_sha256.empty() && config.expected_bytes > 0)
            sam3d::verify_file(model_path, config.expected_bytes, config.expected_sha256);

        auto selection = inference::create_backend_with_fallback(
            config.preferred_provider, config.allow_cpu_fallback
        );

        Ort::Session session{nullptr};
        try
        {
            session = selection.backend->create_session(model_path, config.backend_config);
        }
        catch (const std::exception& error)
        {
            if (selection.active == inference::ExecutionProvider::CPU || !config.allow_cpu_fallback)
                throw;

            selection.backend = inference::create_backend(inference::ExecutionProvider::CPU);
            selection.active = inference::ExecutionProvider::CPU;
            selection.fell_back_to_cpu = true;
            selection.fallback_reason = error.what();
            session = selection.backend->create_session(model_path, config.backend_config);
        }

        Ort::AllocatorWithDefaultOptions alloc;
        std::string in_name = session.GetInputNameAllocated(0, alloc).get();
        std::string out_name = session.GetOutputNameAllocated(0, alloc).get();

        return FaceBlendshapeModel(
            config,
            std::move(selection),
            std::move(session),
            std::move(in_name),
            std::move(out_name)
        );
    }

    std::array<float, kBlendshapeCount> FaceBlendshapeModel::evaluate(
        std::span<const float> landmarks_xyz
    ) const
    {
        if (landmarks_xyz.size() < kFaceLandmarkCount * 3)
            throw std::runtime_error("Expected 478 face landmarks");

        // The blendshape model consumes the x/y pixel coordinates of the
        // 146-landmark subset.
        std::vector<float> input(kBlendshapeLandmarkCount * 2);
        for (std::size_t i = 0; i < kBlendshapeLandmarkCount; ++i)
        {
            const std::size_t src = static_cast<std::size_t>(kBlendshapeLandmarkSubset[i]) * 3;
            input[i * 2 + 0] = landmarks_xyz[src + 0];
            input[i * 2 + 1] = landmarks_xyz[src + 1];
        }

        const std::array<int64_t, 3> in_shape{
            1, static_cast<int64_t>(kBlendshapeLandmarkCount), 2};
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto in_tensor = Ort::Value::CreateTensor<float>(
            mem, input.data(), input.size(), in_shape.data(), in_shape.size()
        );

        const char* in_names[] = {input_name_.c_str()};
        const char* out_names[] = {output_name_.c_str()};

        auto outputs = session_.Run(
            Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1
        );

        const auto info = outputs[0].GetTensorTypeAndShapeInfo();
        const float* ptr = outputs[0].GetTensorData<float>();

        std::array<float, kBlendshapeCount> result{};
        const std::size_t count = std::min<std::size_t>(info.GetElementCount(), kBlendshapeCount);
        for (std::size_t i = 0; i < count; ++i)
            result[i] = ptr[i];

        return result;
    }
}
