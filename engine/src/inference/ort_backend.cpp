#include "inference/ort_backend.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace inference
{
    namespace
    {
        Ort::Env& runtime_environment()
        {
            static auto* env = new Ort::Env(
                ORT_LOGGING_LEVEL_WARNING, "sam3d-blender"
            );
            return *env;
        }
    }

    const char* provider_name(ExecutionProvider provider) noexcept
    {
        switch (provider)
        {
            case ExecutionProvider::CPU:
                return "CPU";
            case ExecutionProvider::CUDA:
                return "CUDA";
            case ExecutionProvider::DirectML:
                return "DirectML";
            case ExecutionProvider::CoreML:
                return "CoreML";
            case ExecutionProvider::ROCm:
                return "ROCm";
        }
        return "Unknown";
    }

    bool is_provider_available(ExecutionProvider provider)
    {
        (void)runtime_environment();
        const auto providers = Ort::GetAvailableProviders();
        const char* name = nullptr;

        switch (provider)
        {
            case ExecutionProvider::CPU:
                name = "CPUExecutionProvider";
                break;
            case ExecutionProvider::CUDA:
                name = "CUDAExecutionProvider";
                break;
            case ExecutionProvider::DirectML:
                name = "DmlExecutionProvider";
                break;
            case ExecutionProvider::CoreML:
                name = "CoreMLExecutionProvider";
                break;
            case ExecutionProvider::ROCm:
                name = "ROCMExecutionProvider";
                break;
        }

        if (!name)
            return false;

        return std::find(providers.begin(), providers.end(), name) != providers.end();
    }

    bool is_provider_implemented(ExecutionProvider provider)
    {
        switch (provider)
        {
            case ExecutionProvider::CPU:
            case ExecutionProvider::CUDA:
            case ExecutionProvider::DirectML:
            case ExecutionProvider::CoreML:
            case ExecutionProvider::ROCm:
                return true;
        }
        return false;
    }

    class OrtBackend final : public InferenceBackend
    {
    public:
        explicit OrtBackend(ExecutionProvider provider)
            : provider_(provider)
        {
        }

        ExecutionProvider provider() const noexcept override
        {
            return provider_;
        }

        Ort::Session create_session(
            const std::filesystem::path& model_path,
            const BackendConfig& config
        ) const override
        {
            (void)runtime_environment();
            if (config.inter_op_num_threads < 0)
                throw std::invalid_argument("inter_op_num_threads cannot be negative");

            if (config.intra_op_num_threads < 0)
                throw std::invalid_argument("intra_op_num_threads cannot be negative");

            if (config.device_id < 0)
                throw std::invalid_argument("device_id cannot be negative");

            Ort::SessionOptions options;

            // Developer diagnostics (opt-in): ORT per-node profile, written when the session is destroyed.
            if (const char* prof = std::getenv("SAM3D_ORT_PROFILE"))
                options.EnableProfiling(std::filesystem::path(prof).c_str());

            if (config.intra_op_num_threads > 0)
                options.SetIntraOpNumThreads(config.intra_op_num_threads);

            if (config.inter_op_num_threads > 0)
                options.SetInterOpNumThreads(config.inter_op_num_threads);

            const std::string dev = std::to_string(config.device_id);
            switch (provider_)
            {
                case ExecutionProvider::CPU:
                    break;
                case ExecutionProvider::CUDA:
                {
                    const auto& api = Ort::GetApi();
                    OrtCUDAProviderOptionsV2* raw_cuda = nullptr;
                    Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw_cuda));
                    std::unique_ptr<
                        OrtCUDAProviderOptionsV2,
                        decltype(api.ReleaseCUDAProviderOptions)
                    > cuda_guard(raw_cuda, api.ReleaseCUDAProviderOptions);

                    // Developer override (opt-in): SAM3D_CUDA_OPTS="key=value;key=value"
                    std::vector<std::string> opt_storage{"device_id", dev};
                    if (const char* extra = std::getenv("SAM3D_CUDA_OPTS"))
                    {
                        const std::string rest(extra);
                        std::size_t pos = 0;
                        while (pos <= rest.size())
                        {
                            const std::size_t end = rest.find(';', pos);
                            const std::string item = rest.substr(
                                pos, end == std::string::npos ? std::string::npos : end - pos
                            );
                            if (!item.empty())
                            {
                                const std::size_t eq = item.find('=');
                                if (eq == std::string::npos || eq == 0)
                                {
                                    throw std::invalid_argument(
                                        "SAM3D_CUDA_OPTS entries must look like key=value: " + item
                                    );
                                }
                                opt_storage.push_back(item.substr(0, eq));
                                opt_storage.push_back(item.substr(eq + 1));
                            }
                            if (end == std::string::npos)
                                break;
                            pos = end + 1;
                        }
                    }

                    std::vector<const char*> keys;
                    std::vector<const char*> values;
                    keys.reserve(opt_storage.size() / 2);
                    values.reserve(opt_storage.size() / 2);
                    for (std::size_t i = 0; i + 1 < opt_storage.size(); i += 2)
                    {
                        keys.push_back(opt_storage[i].c_str());
                        values.push_back(opt_storage[i + 1].c_str());
                    }

                    Ort::ThrowOnError(api.UpdateCUDAProviderOptions(
                        cuda_guard.get(), keys.data(), values.data(), keys.size()
                    ));
                    options.AppendExecutionProvider_CUDA_V2(*cuda_guard);
                    break;
                }
                case ExecutionProvider::DirectML:
                    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
                    options.DisableMemPattern();
                    options.AppendExecutionProvider("DML", {{"device_id", dev}});
                    break;
                case ExecutionProvider::CoreML:
                    options.AppendExecutionProvider("CoreML", {});
                    break;
                case ExecutionProvider::ROCm:
                {
                    OrtROCMProviderOptions rocm_opts{};
                    rocm_opts.device_id = config.device_id;
                    options.AppendExecutionProvider_ROCM(rocm_opts);
                    break;
                }
            }

            return Ort::Session(runtime_environment(), model_path.c_str(), options);
        }

    private:
        ExecutionProvider provider_;
    };

    std::unique_ptr<InferenceBackend> create_backend(ExecutionProvider provider)
    {
        if (!is_provider_available(provider))
        {
            throw std::runtime_error(
                std::string(provider_name(provider)) +
                " execution provider is unavailable in this ONNX Runtime build"
            );
        }

        if (!is_provider_implemented(provider))
        {
            throw std::runtime_error(
                std::string(provider_name(provider)) +
                " execution provider is available but its backend is not implemented"
            );
        }

        return std::make_unique<OrtBackend>(provider);
    }

    BackendSelection create_backend_with_fallback(
        ExecutionProvider preferred,
        bool allow_cpu_fallback
    )
    {
        BackendSelection selection;
        selection.requested = preferred;

        if (preferred == ExecutionProvider::CPU)
        {
            selection.backend = create_backend(ExecutionProvider::CPU);
            selection.active = selection.backend->provider();
            return selection;
        }

        try
        {
            selection.backend = create_backend(preferred);
            selection.active = selection.backend->provider();
            return selection;
        }
        catch (const std::runtime_error& error)
        {
            if (!allow_cpu_fallback)
                throw;

            selection.backend = create_backend(ExecutionProvider::CPU);
            selection.active = selection.backend->provider();
            selection.fell_back_to_cpu = true;
            selection.fallback_reason = error.what();
            return selection;
        }
    }

    Ort::Session create_session_with_fallback(
        const std::filesystem::path& model_path,
        const BackendConfig& config,
        bool allow_cpu_fallback,
        BackendSelection& selection
    )
    {
        try
        {
            return selection.backend->create_session(model_path, config);
        }
        catch (const std::exception& error)
        {
            if (selection.active == ExecutionProvider::CPU || !allow_cpu_fallback)
                throw;

            selection.backend = create_backend(ExecutionProvider::CPU);
            selection.active = ExecutionProvider::CPU;
            selection.fell_back_to_cpu = true;
            selection.fallback_reason = error.what();
            return selection.backend->create_session(model_path, config);
        }
    }

    const Ort::MemoryInfo& default_memory_info()
    {
        static const Ort::MemoryInfo info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault
        );
        return info;
    }

    std::string session_input_name(const Ort::Session& session, std::size_t index)
    {
        Ort::AllocatorWithDefaultOptions alloc;
        return session.GetInputNameAllocated(index, alloc).get();
    }

    std::string session_output_name(const Ort::Session& session, std::size_t index)
    {
        Ort::AllocatorWithDefaultOptions alloc;
        return session.GetOutputNameAllocated(index, alloc).get();
    }

    std::vector<Ort::Value> run_single_input(
        Ort::Session& session,
        const char* input_name,
        std::span<float> input,
        std::span<const std::int64_t> input_shape,
        std::span<const char*> output_names
    )
    {
        auto in_tensor = Ort::Value::CreateTensor<float>(
            default_memory_info(),
            input.data(),
            input.size(),
            input_shape.data(),
            input_shape.size()
        );

        const char* in_names[] = {input_name};
        return session.Run(
            Ort::RunOptions{nullptr},
            in_names,
            &in_tensor,
            1,
            output_names.data(),
            output_names.size()
        );
    }
}
