#include "sam3d/mhr_params.hpp"
#include "sam3d/mhr_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    template <typename T>
    void write_vec(std::ofstream& out, const std::vector<T>& data)
    {
        if (!data.empty())
        {
            out.write(
                reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size() * sizeof(T))
            );
        }
    }

    std::vector<float> random_floats(std::mt19937& rng, std::size_t n, float sigma)
    {
        std::normal_distribution<float> dist(0.0f, sigma);
        std::vector<float> v(n);
        for (float& x : v)
            x = dist(rng);
        return v;
    }

    std::vector<std::int32_t> sorted_random_ints(std::mt19937& rng, std::size_t n, std::int32_t limit)
    {
        std::uniform_int_distribution<std::int32_t> dist(0, limit - 1);
        std::vector<std::int32_t> v(n);
        for (auto& x : v)
            x = dist(rng);
        std::sort(v.begin(), v.end());
        return v;
    }

    std::vector<std::int32_t> random_ints(std::mt19937& rng, std::size_t n, std::int32_t limit)
    {
        std::uniform_int_distribution<std::int32_t> dist(0, limit - 1);
        std::vector<std::int32_t> v(n);
        for (auto& x : v)
            x = dist(rng);
        return v;
    }

    // Full-size bundle with random (but structurally valid) content.
    void write_random_bundle(const std::filesystem::path& dir, std::uint32_t seed)
    {
        std::mt19937 rng(seed);
        std::filesystem::create_directories(dir);
        const std::size_t J = sam3d::kMhrJointCount;
        const std::size_t V = sam3d::kMhrVertexCount;

        {
            std::ofstream out(dir / "body_model.lbs", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                sam3d::kLbsMagic, sam3d::kLbsVersion,
                static_cast<std::uint32_t>(J),
                static_cast<std::uint32_t>(sam3d::kMhrSkinEntryCount),
                static_cast<std::uint32_t>(V),
                static_cast<std::uint32_t>(sam3d::kMhrShapeCoeffCount),
                static_cast<std::uint32_t>(sam3d::kMhrFaceCoeffCount),
                static_cast<std::uint32_t>(sam3d::kMhrParameterColumnCount)
            });

            // parameter transform: ~5% dense
            std::vector<float> ptx(J * 7 * sam3d::kMhrParameterColumnCount, 0.0f);
            std::uniform_real_distribution<float> coin(0.0f, 1.0f);
            std::normal_distribution<float> val(0.0f, 0.3f);
            for (float& x : ptx)
                if (coin(rng) < 0.05f)
                    x = val(rng);
            write_vec(out, ptx);

            write_vec(out, random_floats(rng, J * 3, 5.0f));  // joint offsets

            std::vector<float> prerot(J * 4);
            for (std::size_t j = 0; j < J; ++j)
            {
                auto q = random_floats(rng, 4, 1.0f);
                const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
                for (std::size_t i = 0; i < 4; ++i)
                    prerot[j * 4 + i] = q[i] / n;
            }
            write_vec(out, prerot);

            std::vector<std::int32_t> parents(J, -1);
            for (std::size_t j = 1; j < J; ++j)
                parents[j] = std::uniform_int_distribution<std::int32_t>(0, static_cast<std::int32_t>(j) - 1)(rng);
            write_vec(out, parents);

            std::vector<float> inv_bind(J * 8);
            for (std::size_t j = 0; j < J; ++j)
            {
                const auto t = random_floats(rng, 3, 2.0f);
                auto q = random_floats(rng, 4, 1.0f);
                const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
                for (std::size_t i = 0; i < 3; ++i)
                    inv_bind[j * 8 + i] = t[i];
                for (std::size_t i = 0; i < 4; ++i)
                    inv_bind[j * 8 + 3 + i] = q[i] / n;
                inv_bind[j * 8 + 7] = 0.8f + 0.4f * coin(rng);
            }
            write_vec(out, inv_bind);

            write_vec(out, random_ints(rng, sam3d::kMhrSkinEntryCount, static_cast<std::int32_t>(J)));
            std::vector<float> w(sam3d::kMhrSkinEntryCount);
            for (float& x : w)
                x = coin(rng);
            write_vec(out, w);
            write_vec(out, random_ints(rng, sam3d::kMhrSkinEntryCount, static_cast<std::int32_t>(V)));

            write_vec(out, random_floats(rng, V * 3, 30.0f));
            write_vec(out, random_floats(rng, sam3d::kMhrShapeCoeffCount * V * 3, 0.05f));
            write_vec(out, random_floats(rng, sam3d::kMhrFaceCoeffCount * V * 3, 0.05f));

            write_vec(out, std::vector<float>(68, 0.0f));
            write_vec(out, std::vector<float>(28 * 68, 0.0f));
            write_vec(out, std::vector<float>(54, 0.0f));
            write_vec(out, std::vector<float>(54 * 54, 0.0f));
            write_vec(out, std::vector<std::int32_t>(27, 0));
            write_vec(out, std::vector<std::int32_t>(27, 0));
        }

        {
            const std::size_t nnz1 = 30000;
            const std::size_t nnz2 = 300000;
            std::ofstream out(dir / "correctives.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                sam3d::kCorrectivesMagic, sam3d::kCorrectivesVersion
            });
            write_vec(out, std::vector<std::int32_t>{
                static_cast<std::int32_t>(J),
                static_cast<std::int32_t>(V),
                static_cast<std::int32_t>(sam3d::kMhrCorrectiveFeatureCount),
                static_cast<std::int32_t>(sam3d::kMhrCorrectiveHiddenCount),
                static_cast<std::int32_t>(V * 3),
                static_cast<std::int32_t>(nnz1),
                static_cast<std::int32_t>(nnz2)
            });
            write_vec(out, sorted_random_ints(rng, nnz1, static_cast<std::int32_t>(sam3d::kMhrCorrectiveHiddenCount)));
            write_vec(out, random_ints(rng, nnz1, static_cast<std::int32_t>(sam3d::kMhrCorrectiveFeatureCount)));
            write_vec(out, random_floats(rng, nnz1, 0.05f));
            write_vec(out, sorted_random_ints(rng, nnz2, static_cast<std::int32_t>(V * 3)));
            write_vec(out, random_ints(rng, nnz2, static_cast<std::int32_t>(sam3d::kMhrCorrectiveHiddenCount)));
            write_vec(out, random_floats(rng, nnz2, 0.05f));
        }

        {
            const std::size_t nnz = 500;
            std::ofstream out(dir / "keypoint_mapping.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                static_cast<std::uint32_t>(sam3d::kMhrKeypointCount),
                static_cast<std::uint32_t>(V + J),
                static_cast<std::uint32_t>(nnz)
            });
            struct Entry { std::int32_t r; std::int32_t c; float v; };
            std::vector<std::int32_t> rows(nnz);
            for (std::size_t i = 0; i < sam3d::kMhrKeypointCount; ++i)
                rows[i] = static_cast<std::int32_t>(i);
            const auto extra = random_ints(rng, nnz - sam3d::kMhrKeypointCount, static_cast<std::int32_t>(sam3d::kMhrKeypointCount));
            std::copy(extra.begin(), extra.end(), rows.begin() + static_cast<std::ptrdiff_t>(sam3d::kMhrKeypointCount));
            std::sort(rows.begin(), rows.end());
            const auto cols = random_ints(rng, nnz, static_cast<std::int32_t>(V + J));
            const auto vals = random_floats(rng, nnz, 0.5f);
            std::vector<Entry> entries(nnz);
            for (std::size_t i = 0; i < nnz; ++i)
                entries[i] = {rows[i], cols[i], vals[i]};
            write_vec(out, entries);
        }

        {
            std::ofstream out(dir / "hand_runtime.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                sam3d::kHandRuntimeMagic, sam3d::kHandRuntimeVersion,
                static_cast<std::uint32_t>(J),
                static_cast<std::uint32_t>(sam3d::kMhrNonhandParamCount)
            });
            write_vec(out, std::vector<float>(J * 9, 0.0f));
            write_vec(out, std::vector<float>(3, 0.0f));
            write_vec(out, std::vector<float>(3, 0.0f));
            write_vec(out, std::vector<float>(9, 0.0f));
            std::vector<std::int32_t> nonhand(sam3d::kMhrNonhandParamCount);
            std::iota(nonhand.begin(), nonhand.end(), 0);
            write_vec(out, nonhand);
        }
    }

    void expect_close_vectors(
        const std::vector<float>& actual,
        const std::vector<float>& expected,
        const char* label
    )
    {
        if (actual.size() != expected.size())
            throw std::runtime_error(std::string(label) + ": size mismatch");
        float worst = 0.0f;
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            const float err = std::abs(actual[i] - expected[i]);
            const float tol = 1e-4f + 1e-5f * std::abs(expected[i]);
            if (!(err <= tol))
            {
                throw std::runtime_error(
                    std::string(label) + ": mismatch at " + std::to_string(i) +
                    " expected " + std::to_string(expected[i]) +
                    " got " + std::to_string(actual[i])
                );
            }
            worst = std::max(worst, err);
        }
        std::cout << "  " << label << ": max abs diff " << worst << std::endl;
    }

    double ms_since(std::chrono::steady_clock::time_point t0)
    {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

int main()
{
    const auto dir = std::filesystem::temp_directory_path() / "sam3d_mhr_fast_kp_test";
    try
    {
        std::filesystem::remove_all(dir);
        write_random_bundle(dir, 20260101u);
        const auto model = sam3d::MhrModel::from_directory(dir);

        std::mt19937 rng(7);
        const std::size_t batch = 3;
        const auto id = random_floats(rng, batch * sam3d::kMhrShapeCoeffCount, 1.0f);
        const auto params = random_floats(rng, batch * sam3d::kMhrModelParamCount, 0.3f);
        const auto expr = random_floats(rng, batch * sam3d::kMhrFaceCoeffCount, 0.5f);

        for (const bool corr : {false, true})
        {
            const auto full = model.forward(id, params, expr, corr);
            const auto fast = model.forward_keypoints(id, params, expr, corr);
            expect_close_vectors(fast, full.keypoints, corr ? "keypoints (correctives on)" : "keypoints (correctives off)");
        }

        // Zero coefficients exercise the skip-zero branches
        {
            const std::vector<float> z_id(batch * sam3d::kMhrShapeCoeffCount, 0.0f);
            const std::vector<float> z_expr(batch * sam3d::kMhrFaceCoeffCount, 0.0f);
            expect_close_vectors(
                model.forward_keypoints(z_id, params, z_expr, true),
                model.forward(z_id, params, z_expr, true).keypoints,
                "keypoints (zero shape/face)"
            );
        }

        // decode_raw_mhr: keypoints_only must agree with the full decode, for body and hand modes
        for (const bool hand_model : {false, true})
        {
            const std::size_t n = 2;
            const auto raw = random_floats(rng, n * sam3d::kRawMhrParamCount, 0.3f);
            const auto cam = random_floats(rng, n * sam3d::kRawCameraCount, 0.3f);
            const auto full = sam3d::decode_raw_mhr(model, raw, cam, hand_model, false);
            const auto fast = sam3d::decode_raw_mhr(model, raw, cam, hand_model, true);

            expect_close_vectors(fast.pred_keypoints_3d, full.pred_keypoints_3d,
                                 hand_model ? "decode keypoints (hand model)" : "decode keypoints (body model)");
            if (fast.pred_cam != full.pred_cam || fast.shape != full.shape || fast.scale != full.scale ||
                fast.hand != full.hand || fast.face != full.face ||
                fast.pred_pose_raw != full.pred_pose_raw || fast.mhr_model_params != full.mhr_model_params)
            {
                throw std::runtime_error("decode_raw_mhr: parameter fields differ in keypoints_only mode");
            }
            if (!fast.pred_vertices.empty() || !fast.pred_joint_coords.empty() || !fast.joint_global_rots.empty())
                throw std::runtime_error("keypoints_only mode must not fill mesh/joint outputs");
            if (full.pred_vertices.empty() || full.pred_joint_coords.empty() || full.joint_global_rots.empty())
                throw std::runtime_error("full decode lost mesh/joint outputs");
        }

        // Informational timing (random bundle, batch 1)
        {
            const std::vector<float> id1(id.begin(), id.begin() + sam3d::kMhrShapeCoeffCount);
            const std::vector<float> p1(params.begin(), params.begin() + sam3d::kMhrModelParamCount);
            const std::vector<float> e1(expr.begin(), expr.begin() + sam3d::kMhrFaceCoeffCount);
            constexpr int kIters = 20;
            volatile float sink = 0.0f;

            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i)
                sink = sink + model.forward(id1, p1, e1, true).keypoints[0];
            const double full_ms = ms_since(t0) / kIters;

            t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i)
                sink = sink + model.forward_keypoints(id1, p1, e1, true)[0];
            const double fast_ms = ms_since(t0) / kIters;

            std::cout << "  timing (random bundle, batch 1): forward=" << full_ms
                      << " ms, forward_keypoints=" << fast_ms << " ms" << std::endl;
        }

        std::filesystem::remove_all(dir);
        std::cout << "MHR fast keypoints tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& e)
    {
        std::filesystem::remove_all(dir);
        std::cerr << "MHR fast keypoints test failed: " << e.what() << std::endl;
        return 1;
    }
}
