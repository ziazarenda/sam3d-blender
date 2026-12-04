// Multi-iteration BodyRunner benchmark: times cold load, breaks the load
// into phases, then runs N consecutive inferences in one process to measure
// warm-frame cost and RSS growth (leak smoke test for a persistent worker).
#include "inference/image_io.hpp"
#include "inference/ort_backend.hpp"
#include "inference/person_detector.hpp"
#include "sam3d/body_runner.hpp"
#include "sam3d/file_integrity.hpp"
#include "sam3d/mhr_runtime.hpp"
#include "sam3d/model_manifest.hpp"

#include <onnxruntime_cxx_api.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace
{
    using Clock = std::chrono::steady_clock;

    double elapsed_ms(Clock::time_point start)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    // VmRSS / VmHWM in KiB from /proc/self/status (Linux only; 0 elsewhere).
    long read_status_kib(const std::string& key)
    {
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line))
        {
            if (line.rfind(key, 0) == 0)
            {
                const auto colon = line.find(':');
                if (colon != std::string::npos)
                    return std::strtol(line.c_str() + colon + 1, nullptr, 10);
            }
        }
        return 0;
    }
}

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        std::cerr << "usage: body_runner_bench <bundle_root> <manifest.json> <image> "
                     "<iterations> [detector_manifest] [provider]\n";
        return 2;
    }

    const std::filesystem::path bundle_root = argv[1];
    const std::filesystem::path manifest_path = argv[2];
    const std::filesystem::path image_path = argv[3];
    const int iterations = std::atoi(argv[4]);
    const std::filesystem::path detector_manifest = argc > 5 ? argv[5] : "";
    const std::string provider_name = argc > 6 ? argv[6] : "cpu";

    const auto parse_provider = [](const std::string& name)
    {
        if (name == "cuda") return inference::ExecutionProvider::CUDA;
        if (name == "directml") return inference::ExecutionProvider::DirectML;
        if (name == "coreml") return inference::ExecutionProvider::CoreML;
        if (name == "rocm") return inference::ExecutionProvider::ROCm;
        return inference::ExecutionProvider::CPU;
    };
    const auto provider = parse_provider(provider_name);

    try
    {
        // ---- cold load, phase by phase -----------------------------------
        const auto t_all0 = Clock::now();
        const auto t0 = Clock::now();
        const auto manifest = sam3d::load_model_manifest(manifest_path);
        const double manifest_ms = elapsed_ms(t0);

        sam3d::BodyRunnerConfig config;
        config.verify_integrity = true;
        config.preferred_provider = provider;

        const auto t1 = Clock::now();
        sam3d::verify_model_bundle(bundle_root, manifest, sam3d::BundleScope::BodyOnly);
        const double verify_ms = elapsed_ms(t1);

        const auto t2 = Clock::now();
        const auto mhr = sam3d::MhrModel::from_directory(bundle_root);
        const double mhr_ms = elapsed_ms(t2);

        const auto t3 = Clock::now();
        auto selection = inference::create_backend_with_fallback(provider, true);
        const double backend_ms = elapsed_ms(t3);

        const auto t4 = Clock::now();
        const auto graphs = sam3d::select_graphs(manifest, sam3d::BundleScope::BodyOnly);
        std::map<std::string, Ort::Session> sessions;
        for (const auto* spec : graphs)
            sessions.emplace(spec->role,
                            selection.backend->create_session(
                                bundle_root / spec->path, config.backend_config));
        const double sessions_ms = elapsed_ms(t4);
        sessions.clear();

        const double breakdown_ms = manifest_ms + verify_ms + mhr_ms + backend_ms + sessions_ms;

        // ---- real cold load through the public entry point ----------------
        const auto t5 = Clock::now();
        auto runner = sam3d::BodyRunner::load(bundle_root, manifest_path, config);
        const double runner_load_ms = elapsed_ms(t5);

        const auto t6 = Clock::now();
        const auto image = inference::load_image(image_path);
        const double image_ms = elapsed_ms(t6);

        // Optional detector, loaded once like a persistent worker would.
        double det_load_ms = 0.0;
        double det_infer_ms = 0.0;
        std::vector<float> bboxes;
        if (!detector_manifest.empty())
        {
            const auto td0 = Clock::now();
            inference::DetectorConfig det_config;
            det_config.preferred_provider = provider;
            auto detector = inference::PersonDetector::load_from_manifest(
                detector_manifest, det_config);
            det_load_ms = elapsed_ms(td0);

            const auto td1 = Clock::now();
            const auto dets = detector.detect(image.pixels, image.height, image.width);
            det_infer_ms = elapsed_ms(td1);
            for (const auto& d : dets)
                bboxes.insert(bboxes.end(), {d.x1, d.y1, d.x2, d.y2});
        }
        if (bboxes.empty())
            bboxes = {0.0f, 0.0f,
                      static_cast<float>(image.width),
                      static_cast<float>(image.height)};

        const double cold_total_ms = elapsed_ms(t_all0);

        std::cout << "provider " << provider_name
                  << "\ncold_load_breakdown_ms manifest=" << manifest_ms
                  << " verify=" << verify_ms
                  << " mhr=" << mhr_ms
                  << " backend=" << backend_ms
                  << " sessions=" << sessions_ms
                  << " (sum=" << breakdown_ms << ")\n"
                  << "runner_load_ms " << runner_load_ms << "\n"
                  << "image_load_ms " << image_ms << "\n"
                  << "det_load_ms " << det_load_ms
                  << " det_infer_ms " << det_infer_ms
                  << " people=" << (bboxes.size() / 4) << "\n"
                  << "cold_total_ms " << cold_total_ms << "\n"
                  << "rss_start_kib " << read_status_kib("VmRSS")
                  << " rss_hwm_kib " << read_status_kib("VmHWM") << "\n";

        // ---- warm iterations ---------------------------------------------
        double first_ms = 0.0;
        double rest_sum = 0.0;
        std::uint64_t first_hash = 0;
        bool hash_mismatch = false;
        for (int i = 0; i < iterations; ++i)
        {
            const auto tr = Clock::now();
            const auto result = runner.run(
                image.pixels, image.height, image.width, bboxes);
            const double ms = elapsed_ms(tr);

            // Cheap FNV-1a over the outputs: consecutive runs must be bit-identical.
            std::uint64_t hash = 1469598103934665603ull;
            for (float v : result.pred_joint_coords)
            {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                hash ^= bits;
                hash *= 1099511628211ull;
            }
            for (float v : result.pred_keypoints_3d)
            {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                hash ^= bits;
                hash *= 1099511628211ull;
            }
            if (i == 0)
                first_hash = hash;
            else if (hash != first_hash)
                hash_mismatch = true;
            if (i == 0)
                first_ms = ms;
            else
                rest_sum += ms;
            std::cout << "iter " << i
                      << " ms=" << ms
                      << " batch=" << result.batch_size
                      << " out_hash=" << hash
                      << " rss_kib=" << read_status_kib("VmRSS")
                      << " rss_hwm_kib=" << read_status_kib("VmHWM")
                      << " backbone=" << result.timings.backbone_ms
                      << " dec_onnx=" << result.timings.decoder_onnx_ms
                      << " mhr_fwd=" << result.timings.mhr_forward_ms
                      << " total=" << result.timings.total_ms
                      << "\n";
        }

        if (iterations > 1)
            std::cout << "first_ms " << first_ms << "\n"
                      << "warm_avg_ms " << (rest_sum / (iterations - 1)) << "\n";
        std::cout << "deterministic " << (hash_mismatch ? "NO" : "YES") << "\n";
        std::cout << "rss_end_kib " << read_status_kib("VmRSS")
                  << " rss_hwm_kib " << read_status_kib("VmHWM") << "\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "bench failed: " << error.what() << "\n";
        return 1;
    }
}
