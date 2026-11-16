#pragma once

#include <onnxruntime_cxx_api.h>

#include <filesystem>
#include <memory>
#include <string>

namespace inference
{
    enum class ExecutionProvider
    {
        CPU,
        CUDA,
        DirectML,
        CoreML,
        ROCm
    };

    const char* provider_name(ExecutionProvider provider) noexcept;
    bool is_provider_available(ExecutionProvider provider);
    bool is_provider_implemented(ExecutionProvider provider);

    struct BackendConfig
    {
        int intra_op_num_threads = 0;
        int inter_op_num_threads = 0;
        int device_id = 0;
    };

    class InferenceBackend
    {
    public:
        virtual ~InferenceBackend() = default;

        virtual ExecutionProvider provider() const noexcept = 0;

        virtual Ort::Session create_session(
            const std::filesystem::path& model_path,
            const BackendConfig& config
        ) const = 0;
    };

    struct BackendSelection
    {
        std::unique_ptr<InferenceBackend> backend;
        ExecutionProvider requested = ExecutionProvider::CPU;
        ExecutionProvider active = ExecutionProvider::CPU;
        bool fell_back_to_cpu = false;
        std::string fallback_reason;
    };

    std::unique_ptr<InferenceBackend> create_backend(
        ExecutionProvider provider
    );

    BackendSelection create_backend_with_fallback(
        ExecutionProvider preferred,
        bool allow_cpu_fallback = true
    );
}
