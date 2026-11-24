#pragma once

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

    // Creates a session for `model_path` on `selection.backend`. If session
    // creation fails and `allow_cpu_fallback` is set, `selection` is updated
    // in place (backend, active provider, fallback reason) and the session is
    // created again on CPU. Mirrors the fallback behaviour every model loader
    // needs.
    Ort::Session create_session_with_fallback(
        const std::filesystem::path& model_path,
        const BackendConfig& config,
        bool allow_cpu_fallback,
        BackendSelection& selection
    );

    // Process-wide CPU memory info for session runs; constructing one per
    // call is pure overhead.
    const Ort::MemoryInfo& default_memory_info();

    // Index-based wrappers around the allocator-based Ort name queries.
    std::string session_input_name(const Ort::Session& session, std::size_t index = 0);
    std::string session_output_name(const Ort::Session& session, std::size_t index = 0);

    // Binds a single float input tensor (reusing `default_memory_info()`)
    // and runs it through `session`, returning the requested outputs.
    // ORT's Run() is non-const, hence the mutable session reference.
    std::vector<Ort::Value> run_single_input(
        Ort::Session& session,
        const char* input_name,
        std::span<float> input,
        std::span<const std::int64_t> input_shape,
        std::span<const char*> output_names
    );
}
