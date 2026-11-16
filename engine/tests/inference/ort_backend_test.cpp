#include "inference/ort_backend.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char* argv[])
{
    if (argc != 2)
    {
        std::cerr << "Usage: ort_backend_test <add.onnx>" << std::endl;
        return 2;
    }

    try
    {
        if (!inference::is_provider_available(inference::ExecutionProvider::CPU))
            throw std::runtime_error("CPU provider not detected");

        for (const auto ep : {
                 inference::ExecutionProvider::CPU,
                 inference::ExecutionProvider::CUDA,
                 inference::ExecutionProvider::DirectML,
                 inference::ExecutionProvider::CoreML,
                 inference::ExecutionProvider::ROCm})
        {
            if (!inference::is_provider_implemented(ep))
                throw std::runtime_error("Expected provider to be implemented");
        }

        auto backend = inference::create_backend(inference::ExecutionProvider::CPU);

        inference::BackendConfig invalid_config;
        invalid_config.intra_op_num_threads = -1;
        bool rejected = false;
        try
        {
            (void)backend->create_session(std::filesystem::path(argv[1]), invalid_config);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("Negative intra-op thread count was accepted");

        invalid_config.intra_op_num_threads = 0;
        invalid_config.inter_op_num_threads = -1;
        rejected = false;
        try
        {
            (void)backend->create_session(std::filesystem::path(argv[1]), invalid_config);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("Negative inter-op thread count was accepted");

        invalid_config.inter_op_num_threads = 0;
        invalid_config.device_id = -1;
        rejected = false;
        try
        {
            (void)backend->create_session(std::filesystem::path(argv[1]), invalid_config);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("Negative device_id was accepted");

        inference::BackendConfig config;
        config.intra_op_num_threads = 2;
        config.inter_op_num_threads = 1;

        auto session = backend->create_session(std::filesystem::path(argv[1]), config);

        const std::array<int64_t, 1> shape{2};
        std::array<float, 2> a{1.0F, 2.0F};
        std::array<float, 2> b{3.0F, 4.0F};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<Ort::Value> inputs;
        inputs.push_back(Ort::Value::CreateTensor<float>(
            memory, a.data(), a.size(), shape.data(), shape.size()
        ));
        inputs.push_back(Ort::Value::CreateTensor<float>(
            memory, b.data(), b.size(), shape.data(), shape.size()
        ));

        const char* input_names[] = {"a", "b"};
        const char* output_names[] = {"sum"};

        auto outputs = session.Run(
            Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(), output_names, 1
        );

        const auto* result = outputs[0].GetTensorData<float>();
        if (std::abs(result[0] - 4.0F) > 1e-5F || std::abs(result[1] - 6.0F) > 1e-5F)
            throw std::runtime_error("Unexpected inference output");

        if (backend->provider() != inference::ExecutionProvider::CPU)
            throw std::runtime_error("Unexpected active provider");

        auto fallback = inference::create_backend_with_fallback(
            inference::ExecutionProvider::CUDA, true
        );
        if (!fallback.backend || fallback.requested != inference::ExecutionProvider::CUDA)
            throw std::runtime_error("GPU-to-CPU fallback selection failed");

        if (inference::is_provider_available(inference::ExecutionProvider::CUDA))
        {
            if (fallback.active != inference::ExecutionProvider::CUDA || fallback.fell_back_to_cpu)
                throw std::runtime_error("Expected CUDA backend when CUDA EP is available");
        }
        else
        {
            if (fallback.active != inference::ExecutionProvider::CPU ||
                !fallback.fell_back_to_cpu ||
                fallback.fallback_reason.empty())
            {
                throw std::runtime_error("Expected CPU fallback when CUDA EP is unavailable");
            }

            bool strict_rejected = false;
            try
            {
                (void)inference::create_backend_with_fallback(
                    inference::ExecutionProvider::CUDA, false
                );
            }
            catch (const std::runtime_error&)
            {
                strict_rejected = true;
            }
            if (!strict_rejected)
                throw std::runtime_error("Strict GPU request did not fail");
        }

        auto fb_session = fallback.backend->create_session(std::filesystem::path(argv[1]), config);
        std::vector<Ort::Value> fb_inputs;
        fb_inputs.push_back(Ort::Value::CreateTensor<float>(
            memory, a.data(), a.size(), shape.data(), shape.size()
        ));
        fb_inputs.push_back(Ort::Value::CreateTensor<float>(
            memory, b.data(), b.size(), shape.data(), shape.size()
        ));
        auto fb_out = fb_session.Run(
            Ort::RunOptions{nullptr}, input_names, fb_inputs.data(), fb_inputs.size(), output_names, 1
        );
        const auto* fb_res = fb_out[0].GetTensorData<float>();
        if (std::abs(fb_res[0] - 4.0F) > 1e-5F || std::abs(fb_res[1] - 6.0F) > 1e-5F)
            throw std::runtime_error("Unexpected fallback backend output");

        std::cout << "ORT backend test: OK ("
                  << inference::provider_name(fallback.active) << ")" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "ORT backend test failed: " << error.what() << std::endl;
        return 1;
    }
}
