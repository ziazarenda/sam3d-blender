#include "sam3d/body_runner.hpp"
#include "sam3d/file_integrity.hpp"
#include "sam3d/rotations.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace sam3d
{
    namespace
    {
        float fp16_to_float(std::uint16_t h) noexcept
        {
            const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
            const std::uint32_t exp = (h >> 10) & 0x1Fu;
            const std::uint32_t mant = h & 0x03FFu;

            std::uint32_t out = 0;
            if (exp == 0)
            {
                if (mant == 0)
                {
                    out = sign;
                }
                else
                {
                    std::uint32_t m = mant;
                    int e = -14;
                    while ((m & 0x0400u) == 0)
                    {
                        m <<= 1;
                        --e;
                    }
                    m &= 0x03FFu;
                    out = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
                }
            }
            else if (exp == 0x1Fu)
            {
                out = sign | 0x7F800000u | (mant << 13);
            }
            else
            {
                out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
            }

            return std::bit_cast<float>(out);
        }

        float fp16_bits_to_float(std::uint16_t h) noexcept
        {
            return fp16_to_float(h);
        }

        std::vector<float> extract_float_tensor(const Ort::Value& value)
        {
            const auto info = value.GetTensorTypeAndShapeInfo();
            const std::size_t count = info.GetElementCount();
            const auto elem_type = info.GetElementType();

            std::vector<float> out(count);
            if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            {
                const float* ptr = value.GetTensorData<float>();
                std::copy_n(ptr, count, out.data());
                return out;
            }
            if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
            {
                const auto* ptr = value.GetTensorData<Ort::Float16_t>();
                for (std::size_t i = 0; i < count; ++i)
                    out[i] = fp16_bits_to_float(ptr[i].val);
                return out;
            }

            throw std::runtime_error("Unsupported floating-point ONNX tensor element type");
        }

        std::vector<float> nchw_to_nhwc_tokens(
            const std::vector<float>& src,
            const std::vector<int64_t>& shape
        )
        {
            if (shape.size() != 4)
                throw std::runtime_error("Expected 4D [B, C, H, W] feature tensor");

            const std::size_t B = static_cast<std::size_t>(shape[0]);
            const std::size_t C = static_cast<std::size_t>(shape[1]);
            const std::size_t H = static_cast<std::size_t>(shape[2]);
            const std::size_t W = static_cast<std::size_t>(shape[3]);
            const std::size_t HW = H * W;

            std::vector<float> out(B * HW * C);
            for (std::size_t b = 0; b < B; ++b)
            {
                for (std::size_t c = 0; c < C; ++c)
                {
                    for (std::size_t hw = 0; hw < HW; ++hw)
                    {
                        out[(b * HW + hw) * C + c] =
                            src[(b * C + c) * HW + hw];
                    }
                }
            }
            return out;
        }

        std::array<float, 9> mat3_mul(
            const std::array<float, 9>& a,
            const std::array<float, 9>& b
        ) noexcept
        {
            std::array<float, 9> out{};
            for (std::size_t r = 0; r < 3; ++r)
            {
                for (std::size_t c = 0; c < 3; ++c)
                {
                    out[r * 3 + c] =
                        a[r * 3 + 0] * b[0 * 3 + c] +
                        a[r * 3 + 1] * b[1 * 3 + c] +
                        a[r * 3 + 2] * b[2 * 3 + c];
                }
            }
            return out;
        }

        double elapsed_ms(std::chrono::steady_clock::time_point start) noexcept
        {
            const auto now = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(now - start).count();
        }

        std::array<float, 9> extract_joint_rot(
            std::span<const float> rots,
            std::size_t batch_idx,
            std::size_t joint_idx
        ) noexcept
        {
            std::array<float, 9> out{};
            const std::size_t off = (batch_idx * kMhrJointCount + joint_idx) * 9;
            std::copy_n(rots.data() + off, 9, out.data());
            return out;
        }
    }

    BodyRunner::BodyRunner(
        ModelManifest manifest,
        MhrModel mhr,
        inference::BackendSelection selection,
        bool include_hands,
        std::map<std::string, GraphSpec> graph_specs,
        std::map<std::string, Ort::Session> sessions
    )
        : manifest_(std::move(manifest))
        , mhr_(std::move(mhr))
        , backend_(std::move(selection.backend))
        , active_provider_(selection.active)
        , fell_back_to_cpu_(selection.fell_back_to_cpu)
        , fallback_reason_(std::move(selection.fallback_reason))
        , include_hands_(include_hands)
        , graph_specs_(std::move(graph_specs))
        , sessions_(std::move(sessions))
    {
    }

    BodyRunner BodyRunner::load(
        const std::filesystem::path& bundle_root,
        const std::filesystem::path& manifest_path,
        const BodyRunnerConfig& config
    )
    {
        auto manifest = load_model_manifest(manifest_path);
        const BundleScope scope = config.include_hands
            ? BundleScope::Full
            : BundleScope::BodyOnly;

        if (config.verify_integrity)
            verify_model_bundle(bundle_root, manifest, scope);

        auto mhr = MhrModel::from_directory(bundle_root);

        auto selection = inference::create_backend_with_fallback(
            config.preferred_provider, config.allow_cpu_fallback
        );

        const auto selected_graphs = select_graphs(manifest, scope);
        std::map<std::string, GraphSpec> graph_specs;
        std::map<std::string, Ort::Session> sessions;

        for (const GraphSpec* spec : selected_graphs)
            graph_specs.emplace(spec->role, *spec);

        auto build_sessions = [&](const inference::InferenceBackend& backend)
        {
            sessions.clear();
            for (const GraphSpec* spec : selected_graphs)
            {
                sessions.emplace(
                    spec->role,
                    backend.create_session(
                        bundle_root / spec->path, config.backend_config
                    )
                );
            }
        };

        try
        {
            build_sessions(*selection.backend);
        }
        catch (const std::exception& error)
        {
            if (selection.active == inference::ExecutionProvider::CPU ||
                !config.allow_cpu_fallback)
            {
                throw;
            }
            selection.backend = inference::create_backend(
                inference::ExecutionProvider::CPU
            );
            selection.active = inference::ExecutionProvider::CPU;
            selection.fell_back_to_cpu = true;
            selection.fallback_reason = error.what();
            build_sessions(*selection.backend);
        }

        return BodyRunner(
            std::move(manifest),
            std::move(mhr),
            std::move(selection),
            config.include_hands,
            std::move(graph_specs),
            std::move(sessions)
        );
    }

    BodyRunner::TensorData BodyRunner::run_backbone(const inference::CropBatch& batch)
    {
        const auto& spec = graph_specs_.at("backbone");
        auto& session = sessions_.at("backbone");

        const auto bb_fp16 = backbone_input(batch);
        const std::array<int64_t, 4> shape{
            static_cast<int64_t>(batch.batch_size),
            3,
            static_cast<int64_t>(inference::kImageSize),
            static_cast<int64_t>(inference::kBackboneWidth)
        };

        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const auto in_type = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();

        std::vector<Ort::Float16_t> fp16_buf;
        std::vector<float> fp32_buf;
        Ort::Value input_tensor{nullptr};

        if (in_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
        {
            fp16_buf.resize(bb_fp16.size());
            for (std::size_t i = 0; i < bb_fp16.size(); ++i)
                fp16_buf[i] = Ort::Float16_t::FromBits(bb_fp16[i]);

            input_tensor = Ort::Value::CreateTensor<Ort::Float16_t>(
                mem, fp16_buf.data(), fp16_buf.size(), shape.data(), shape.size()
            );
        }
        else if (in_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        {
            fp32_buf.resize(bb_fp16.size());
            for (std::size_t i = 0; i < bb_fp16.size(); ++i)
                fp32_buf[i] = fp16_bits_to_float(bb_fp16[i]);

            input_tensor = Ort::Value::CreateTensor<float>(
                mem, fp32_buf.data(), fp32_buf.size(), shape.data(), shape.size()
            );
        }
        else
        {
            throw std::runtime_error("Unsupported backbone input tensor element type");
        }

        const char* in_names[] = {spec.inputs.at("image").c_str()};
        const char* out_names[] = {spec.outputs.at("features").c_str()};

        auto outputs = session.Run(
            Ort::RunOptions{nullptr}, in_names, &input_tensor, 1, out_names, 1
        );

        TensorData result;
        result.shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        result.data = extract_float_tensor(outputs[0]);
        return result;
    }

    std::map<std::string, BodyRunner::TensorData> BodyRunner::run_float_graph(
        const std::string& role,
        const std::map<std::string, const TensorData*>& float_inputs,
        const std::map<std::string, std::pair<std::vector<int64_t>, std::span<const int64_t>>>& int64_inputs
    )
    {
        const auto& spec = graph_specs_.at(role);
        auto& session = sessions_.at(role);

        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<const char*> in_names;
        std::vector<Ort::Value> in_values;
        in_names.reserve(spec.inputs.size());
        in_values.reserve(spec.inputs.size());

        for (const auto& [logical_name, tensor_name] : spec.inputs)
        {
            in_names.push_back(tensor_name.c_str());

            if (const auto fit = float_inputs.find(logical_name); fit != float_inputs.end())
            {
                const TensorData* td = fit->second;
                in_values.push_back(Ort::Value::CreateTensor<float>(
                    mem,
                    const_cast<float*>(td->data.data()),
                    td->data.size(),
                    td->shape.data(),
                    td->shape.size()
                ));
            }
            else if (const auto iit = int64_inputs.find(logical_name); iit != int64_inputs.end())
            {
                const auto& [shape, span_vals] = iit->second;
                in_values.push_back(Ort::Value::CreateTensor<int64_t>(
                    mem,
                    const_cast<int64_t*>(span_vals.data()),
                    span_vals.size(),
                    shape.data(),
                    shape.size()
                ));
            }
            else
            {
                throw std::runtime_error(
                    role + " is missing logical input: " + logical_name
                );
            }
        }

        std::vector<std::string> logical_outputs;
        std::vector<const char*> out_names;
        logical_outputs.reserve(spec.outputs.size());
        out_names.reserve(spec.outputs.size());

        for (const auto& [logical_name, tensor_name] : spec.outputs)
        {
            logical_outputs.push_back(logical_name);
            out_names.push_back(tensor_name.c_str());
        }

        auto ort_outputs = session.Run(
            Ort::RunOptions{nullptr},
            in_names.data(),
            in_values.data(),
            in_values.size(),
            out_names.data(),
            out_names.size()
        );

        std::map<std::string, TensorData> result;
        for (std::size_t i = 0; i < logical_outputs.size(); ++i)
        {
            TensorData td;
            td.shape = ort_outputs[i].GetTensorTypeAndShapeInfo().GetShape();
            td.data = extract_float_tensor(ort_outputs[i]);
            result.emplace(logical_outputs[i], std::move(td));
        }

        return result;
    }

    BodyRunner::BranchOutput BodyRunner::run_branch(
        const std::string& branch,
        const TensorData& features,
        const inference::CropBatch& batch,
        const TensorData& prompt_points,
        const std::vector<int64_t>& prompt_labels_shape,
        std::span<const int64_t> prompt_labels,
        const TensorData& prev_est,
        bool use_initial_estimate,
        double* out_onnx_ms,
        double* out_mhr_ms
    )
    {
        const std::size_t B = batch.batch_size;
        const int64_t Bi = static_cast<int64_t>(B);
        const bool is_hand = (branch == "hand");

        const TensorData cond_td{
            {Bi, 3},
            inference::decoder_condition(batch)
        };
        const TensorData ray_td{
            {Bi, 2, static_cast<int64_t>(inference::kImageSize), static_cast<int64_t>(inference::kBackboneWidth)},
            inference::ray_condition(batch)
        };
        const std::vector<int64_t> use_init_vals(B, use_initial_estimate ? 1 : 0);
        double total_mhr_ms = 0.0;
        const auto branch_start = std::chrono::steady_clock::now();

        auto initialized = run_float_graph(
            "token_initializer." + branch,
            {
                {"features", &features},
                {"condition_info", &cond_td},
                {"ray_cond", &ray_td},
                {"prompt_points", &prompt_points},
                {"prev_estimate", &prev_est}
            },
            {
                {"prompt_labels", {prompt_labels_shape, prompt_labels}},
                {"use_initial_estimate", {{Bi}, use_init_vals}}
            }
        );

        TensorData tokens = std::move(initialized.at("tokens"));
        TensorData token_pe = std::move(initialized.at("token_pe"));
        const TensorData image_features = std::move(initialized.at("image_features"));
        const TensorData image_pe_features = std::move(initialized.at("image_pe"));

        if (image_features.shape.size() != 4 || image_pe_features.shape.size() != 4)
            throw std::runtime_error("token_initializer." + branch + " must output 4D image features/PE");

        const int64_t C_feat = image_features.shape[1];
        const int64_t HW_feat = image_features.shape[2] * image_features.shape[3];

        const TensorData image_tokens{
            {Bi, HW_feat, C_feat},
            nchw_to_nhwc_tokens(image_features.data, image_features.shape)
        };
        const TensorData image_pe{
            {Bi, HW_feat, C_feat},
            nchw_to_nhwc_tokens(image_pe_features.data, image_pe_features.shape)
        };

        BranchOutput out;
        for (int index = 0; index < 6; ++index)
        {
            const std::string layer_role =
                "decoder." + branch + ".layer." + std::to_string(index);
            auto dec_out = run_float_graph(
                layer_role,
                {
                    {"tokens", &tokens},
                    {"image_tokens", &image_tokens},
                    {"token_pe", &token_pe},
                    {"image_pe", &image_pe}
                }
            );
            tokens = std::move(dec_out.at("tokens_out"));

            auto norm_out = run_float_graph(
                "decoder." + branch + ".final_norm",
                {{"tokens", &tokens}}
            );
            out.normalized_tokens = std::move(norm_out.at("normalized_tokens"));
            if (out.normalized_tokens.shape.size() != 3 ||
                out.normalized_tokens.shape[0] != Bi)
            {
                throw std::runtime_error(
                    "decoder." + branch + ".final_norm must output 3D [B, T, D]"
                );
            }

            const std::size_t T = static_cast<std::size_t>(out.normalized_tokens.shape[1]);
            const std::size_t D = static_cast<std::size_t>(out.normalized_tokens.shape[2]);

            TensorData pose_token;
            pose_token.shape = {Bi, static_cast<int64_t>(D)};
            pose_token.data.resize(B * D);
            for (std::size_t b = 0; b < B; ++b)
            {
                std::copy_n(
                    out.normalized_tokens.data.data() + b * T * D,
                    D,
                    pose_token.data.data() + b * D
                );
            }

            const auto head = run_float_graph(
                "raw_head." + branch,
                {{"pose_token", &pose_token}}
            );
            const TensorData& raw_mhr = head.at("raw_mhr_parameters");
            const TensorData& raw_cam = head.at("raw_camera");

            const auto mhr_t0 = std::chrono::steady_clock::now();
            // Layers 0-4 only feed keypoints back into the keypoint updater; only the last
            // layer's full geometry is returned, so skip the mesh work for the earlier ones.
            out.decoded = decode_raw_mhr(
                mhr_, raw_mhr.data, raw_cam.data, is_hand, /*keypoints_only=*/index < 5
            );
            total_mhr_ms += elapsed_ms(mhr_t0);
            out.projection = inference::project_camera(
                out.decoded.pred_cam,
                out.decoded.pred_keypoints_3d,
                kMhrKeypointCount,
                batch,
                is_hand ? 10.0f : 1.0f
            );

            if (index < 5)
            {
                const TensorData kp2_crop_td{
                    {Bi, static_cast<int64_t>(kMhrKeypointCount), 2},
                    out.projection.pred_keypoints_2d_cropped
                };
                const TensorData kp_depth_td{
                    {Bi, static_cast<int64_t>(kMhrKeypointCount)},
                    out.projection.pred_keypoints_2d_depth
                };
                const TensorData kp3_td{
                    {Bi, static_cast<int64_t>(kMhrKeypointCount), 3},
                    out.decoded.pred_keypoints_3d
                };

                auto upd = run_float_graph(
                    "keypoint_updater." + branch,
                    {
                        {"tokens", &tokens},
                        {"token_pe", &token_pe},
                        {"image_features", &image_features},
                        {"keypoints_2d_crop", &kp2_crop_td},
                        {"keypoint_depth", &kp_depth_td},
                        {"keypoints_3d", &kp3_td}
                    }
                );
                tokens = std::move(upd.at("updated_tokens"));
                token_pe = std::move(upd.at("updated_token_pe"));
            }
        }

        const double total_branch_ms = elapsed_ms(branch_start);
        if (out_mhr_ms) *out_mhr_ms += total_mhr_ms;
        if (out_onnx_ms) *out_onnx_ms += std::max(0.0, total_branch_ms - total_mhr_ms);
        return out;
    }

    std::tuple<BodyRunner::BranchOutput, BodyRunner::TensorData>
    BodyRunner::run_initial_branch(
        const std::string& branch,
        const inference::CropBatch& batch,
        double* out_backbone_ms,
        double* out_onnx_ms,
        double* out_mhr_ms
    )
    {
        const auto bb_t0 = std::chrono::steady_clock::now();
        TensorData features = run_backbone(batch);
        if (out_backbone_ms)
            *out_backbone_ms += elapsed_ms(bb_t0);

        const std::size_t B = batch.batch_size;
        const int64_t Bi = static_cast<int64_t>(B);

        const TensorData prompt_pts{
            {Bi, 1, 2},
            std::vector<float>(B * 2, 0.0f)
        };
        const std::vector<int64_t> prompt_labels(B, -2);
        const TensorData prev_est{
            {Bi, static_cast<int64_t>(kPreviousEstimateCount)},
            std::vector<float>(B * kPreviousEstimateCount, 0.0f)
        };

        auto branch_out = run_branch(
            branch,
            features,
            batch,
            prompt_pts,
            {Bi, 1},
            prompt_labels,
            prev_est,
            true,
            out_onnx_ms,
            out_mhr_ms
        );
        return {std::move(branch_out), std::move(features)};
    }

    BodyPoseOutput BodyRunner::run_body_only(
        const inference::CropBatch& body_batch,
        double crop_ms
    )
    {
        BodyRunTimings timings;
        timings.crop_ms = crop_ms;
        const auto t0 = std::chrono::steady_clock::now();

        auto [body_out, _] = run_initial_branch(
            "body", body_batch,
            &timings.backbone_ms,
            &timings.decoder_onnx_ms,
            &timings.mhr_forward_ms
        );
        timings.total_ms = crop_ms + elapsed_ms(t0);

        BodyPoseOutput out;
        out.batch_size = body_batch.batch_size;
        out.pred_keypoints_3d = std::move(body_out.decoded.pred_keypoints_3d);
        out.pred_keypoints_2d = std::move(body_out.projection.pred_keypoints_2d);
        out.pred_cam_t = std::move(body_out.projection.pred_cam_t);
        out.focal_length = std::move(body_out.projection.focal_length);
        out.global_rot = std::move(body_out.decoded.global_rot);
        out.scale_params = std::move(body_out.decoded.scale);
        out.pred_joint_coords = std::move(body_out.decoded.pred_joint_coords);
        out.pred_global_rots = std::move(body_out.decoded.joint_global_rots);
        out.pred_fused_global_rots = out.pred_global_rots;
        out.pred_vertices = std::move(body_out.decoded.pred_vertices);
        out.face_expression = std::move(body_out.decoded.face_coeffs);
        out.timings = timings;
        return out;
    }

    BodyPoseOutput BodyRunner::run_full_hand(
        std::span<const std::uint8_t> image_rgb,
        std::size_t height,
        std::size_t width,
        const inference::CropBatch& body_batch,
        double crop_ms
    )
    {
        BodyRunTimings timings;
        timings.crop_ms = crop_ms;
        const auto t0 = std::chrono::steady_clock::now();

        const std::size_t B = body_batch.batch_size;
        const int64_t Bi = static_cast<int64_t>(B);

        auto [body_out, body_features] = run_initial_branch(
            "body", body_batch,
            &timings.backbone_ms,
            &timings.decoder_onnx_ms,
            &timings.mhr_forward_ms
        );
        const auto hbox_t0 = std::chrono::steady_clock::now();

        // tokens[:, 3:5] -> hand_box_head
        const auto& norm_shape = body_out.normalized_tokens.shape;
        if (norm_shape.size() != 3 || norm_shape[1] < 5)
            throw std::runtime_error("Body normalized tokens missing hand detector tokens [3:5]");

        const std::size_t T = static_cast<std::size_t>(norm_shape[1]);
        const std::size_t D = static_cast<std::size_t>(norm_shape[2]);

        TensorData hand_tokens_td;
        hand_tokens_td.shape = {Bi, 2, static_cast<int64_t>(D)};
        hand_tokens_td.data.resize(B * 2 * D);
        for (std::size_t b = 0; b < B; ++b)
        {
            const float* src = body_out.normalized_tokens.data.data() + b * T * D;
            std::copy_n(src + 3 * D, 2 * D, hand_tokens_td.data.data() + b * 2 * D);
        }

        const auto hbox_out = run_float_graph(
            "hand_box_head",
            {{"hand_tokens", &hand_tokens_td}}
        );
        const auto hboxes = inference::hand_boxes_from_tokens(
            hbox_out.at("hand_boxes").data,
            body_batch
        );

        timings.hand_box_ms = elapsed_ms(hbox_t0);

        const auto hand_t0 = std::chrono::steady_clock::now();
        // original_local_wrist: [B, 2, 3, 3] for indices (41, 43, 42) and (31, 33, 32)
        constexpr std::array<std::size_t, 6> kWristPoseIndices{41, 43, 42, 31, 33, 32};
        std::vector<float> orig_wrist_euler(B * 2 * 3);
        for (std::size_t b = 0; b < B; ++b)
        {
            const float* bp = body_out.decoded.body_pose.data() + b * kBodyPoseCount;
            for (std::size_t k = 0; k < 6; ++k)
                orig_wrist_euler[b * 6 + k] = bp[kWristPoseIndices[k]];
        }
        const auto original_local_wrist = euler_xzy_to_matrix(orig_wrist_euler);

        // Prepare flipped image & left/right crops (padding = 0.9)
        const auto flipped_img = inference::flip_rgb_horizontal(image_rgb, height, width);
        std::vector<float> flipped_left_xyxy(B * 4);
        const float wf = static_cast<float>(width);
        for (std::size_t b = 0; b < B; ++b)
        {
            flipped_left_xyxy[b * 4 + 0] = wf - hboxes.left_xyxy[b * 4 + 2] - 1.0f;
            flipped_left_xyxy[b * 4 + 1] = hboxes.left_xyxy[b * 4 + 1];
            flipped_left_xyxy[b * 4 + 2] = wf - hboxes.left_xyxy[b * 4 + 0] - 1.0f;
            flipped_left_xyxy[b * 4 + 3] = hboxes.left_xyxy[b * 4 + 3];
        }

        std::array<float, 9> right_k{};
        std::copy_n(body_batch.camera_intrinsics.data(), 9, right_k.data());
        std::array<float, 9> left_k = right_k;
        left_k[2] = (wf - 1.0f) - left_k[2];

        auto left_batch = inference::prepare_crop_batch(
            flipped_img, height, width, flipped_left_xyxy, 0.9f,
            std::span<const float>(left_k)
        );
        const auto right_batch = inference::prepare_crop_batch(
            image_rgb, height, width, hboxes.right_xyxy, 0.9f,
            std::span<const float>(right_k)
        );

        auto [left_out, _l_feat] = run_initial_branch("hand", left_batch, nullptr, nullptr, &timings.mhr_forward_ms);
        auto [right_out, _r_feat] = run_initial_branch("hand", right_batch, nullptr, nullptr, &timings.mhr_forward_ms);

        // Mirror left hand outputs back to unflipped convention
        const auto sc_mean = mhr_.scale_mean();
        const auto sc_comp = mhr_.scale_components();
        const float mean_r = sc_mean[8];
        const float mean_l = sc_mean[9];
        const float comp_r = sc_comp[8 * 68 + 8];
        const float comp_l = sc_comp[9 * 68 + 9];

        for (std::size_t b = 0; b < B; ++b)
        {
            left_out.decoded.scale[b * kScaleParamCount + 9] =
                (mean_r + comp_r * left_out.decoded.scale[b * kScaleParamCount + 8] - mean_l) /
                comp_l;

            float* l_rots = left_out.decoded.joint_global_rots.data() + b * kMhrJointCount * 9;
            std::copy_n(l_rots + 42 * 9, 9, l_rots + 78 * 9);
            for (std::size_t k = 3; k < 9; ++k)
                l_rots[78 * 9 + k] *= -1.0f;

            float* l_hand = left_out.decoded.hand.data() + b * kHandPoseCount;
            std::copy_n(l_hand + 54, 54, l_hand);

            left_batch.bbox_center[b * 2 + 0] = wf - left_batch.bbox_center[b * 2 + 0] - 1.0f;
        }

        // Wrist fusion & hand validity masks
        const auto jrot_bind = mhr_.joint_rotation();
        std::array<float, 9> bind_77{};
        std::array<float, 9> bind_41{};
        std::copy_n(jrot_bind.data() + 77 * 9, 9, bind_77.data());
        std::copy_n(jrot_bind.data() + 41 * 9, 9, bind_41.data());

        std::vector<float> wrist_zero(B * 2 * 9);
        std::vector<float> predicted_wrist(B * 2 * 9);
        for (std::size_t b = 0; b < B; ++b)
        {
            const auto low_l = extract_joint_rot(body_out.decoded.joint_global_rots, b, 76);
            const auto low_r = extract_joint_rot(body_out.decoded.joint_global_rots, b, 40);
            const auto wz_l = mat3_mul(low_l, bind_77);
            const auto wz_r = mat3_mul(low_r, bind_41);
            std::copy_n(wz_l.data(), 9, wrist_zero.data() + (b * 2 + 0) * 9);
            std::copy_n(wz_r.data(), 9, wrist_zero.data() + (b * 2 + 1) * 9);

            const auto pw_l = extract_joint_rot(left_out.decoded.joint_global_rots, b, 78);
            const auto pw_r = extract_joint_rot(right_out.decoded.joint_global_rots, b, 42);
            std::copy_n(pw_l.data(), 9, predicted_wrist.data() + (b * 2 + 0) * 9);
            std::copy_n(pw_r.data(), 9, predicted_wrist.data() + (b * 2 + 1) * 9);
        }

        const auto fused_local_init = fused_local_wrist(predicted_wrist, wrist_zero);
        const auto angle_diff_init = rotation_angle_difference(
            original_local_wrist, fused_local_init
        );

        std::vector<float> right_wrist_xy(B * 2);
        std::vector<float> left_wrist_xy(B * 2);
        std::vector<float> body_right_elbow_xy(B * 2);
        std::vector<float> body_left_elbow_xy(B * 2);
        std::vector<bool> hand_valid(B * 2, false);

        for (std::size_t b = 0; b < B; ++b)
        {
            const float* r_kp2 = right_out.projection.pred_keypoints_2d.data() + b * kMhrKeypointCount * 2;
            const float* l_kp2 = left_out.projection.pred_keypoints_2d.data() + b * kMhrKeypointCount * 2;
            const float* b_kp2 = body_out.projection.pred_keypoints_2d.data() + b * kMhrKeypointCount * 2;

            right_wrist_xy[b * 2 + 0] = r_kp2[41 * 2 + 0];
            right_wrist_xy[b * 2 + 1] = r_kp2[41 * 2 + 1];

            left_wrist_xy[b * 2 + 0] = wf - l_kp2[41 * 2 + 0] - 1.0f;
            left_wrist_xy[b * 2 + 1] = l_kp2[41 * 2 + 1];

            body_right_elbow_xy[b * 2 + 0] = b_kp2[8 * 2 + 0];
            body_right_elbow_xy[b * 2 + 1] = b_kp2[8 * 2 + 1];

            body_left_elbow_xy[b * 2 + 0] = b_kp2[7 * 2 + 0];
            body_left_elbow_xy[b * 2 + 1] = b_kp2[7 * 2 + 1];

            const bool valid_box_l =
                left_batch.bbox_scale[b * 2 + 0] > 64.0f &&
                left_batch.bbox_scale[b * 2 + 1] > 64.0f;
            const bool valid_box_r =
                right_batch.bbox_scale[b * 2 + 0] > 64.0f &&
                right_batch.bbox_scale[b * 2 + 1] > 64.0f;

            float max_abs_l = 0.0f;
            float max_abs_r = 0.0f;
            const float* l_crop = left_out.projection.pred_keypoints_2d_cropped.data() + b * kMhrKeypointCount * 2;
            const float* r_crop = right_out.projection.pred_keypoints_2d_cropped.data() + b * kMhrKeypointCount * 2;
            for (std::size_t k = 0; k < kMhrKeypointCount * 2; ++k)
            {
                max_abs_l = std::max(max_abs_l, std::abs(l_crop[k]));
                max_abs_r = std::max(max_abs_r, std::abs(r_crop[k]));
            }
            const bool valid_in_l = max_abs_l < 0.5f;
            const bool valid_in_r = max_abs_r < 0.5f;

            // Preserve reference crossed scale denominators
            const float r_dx = right_wrist_xy[b * 2 + 0] - b_kp2[41 * 2 + 0];
            const float r_dy = right_wrist_xy[b * 2 + 1] - b_kp2[41 * 2 + 1];
            const float r_dist = std::sqrt(r_dx * r_dx + r_dy * r_dy) / left_batch.bbox_scale[b * 2 + 0];

            const float l_dx = left_wrist_xy[b * 2 + 0] - b_kp2[62 * 2 + 0];
            const float l_dy = left_wrist_xy[b * 2 + 1] - b_kp2[62 * 2 + 1];
            const float l_dist = std::sqrt(l_dx * l_dx + l_dy * l_dy) / right_batch.bbox_scale[b * 2 + 0];

            hand_valid[b * 2 + 0] =
                (angle_diff_init[b * 2 + 0] < 1.4f) && valid_box_l && valid_in_l && (l_dist < 0.25f);
            hand_valid[b * 2 + 1] =
                (angle_diff_init[b * 2 + 1] < 1.4f) && valid_box_r && valid_in_r && (r_dist < 0.25f);
        }

        timings.hand_branch_ms = elapsed_ms(hand_t0);
        const auto refine_t0 = std::chrono::steady_clock::now();
        // Prompted body refinement pass
        const auto rw_crop = inference::full_to_crop(body_batch, right_wrist_xy, 1);
        const auto lw_crop = inference::full_to_crop(body_batch, left_wrist_xy, 1);
        const auto re_crop = inference::full_to_crop(body_batch, body_right_elbow_xy, 1);
        const auto le_crop = inference::full_to_crop(body_batch, body_left_elbow_xy, 1);

        constexpr std::array<int64_t, 4> kBaseLabels{41, 62, 8, 7};
        if (B > 1)
        {
            TensorData prompt_pts;
            prompt_pts.shape = {Bi, 4, 2};
            prompt_pts.data.resize(B * 4 * 2);
            std::vector<int64_t> prompt_labels(B * 4);

            for (std::size_t b = 0; b < B; ++b)
            {
                const std::array<std::array<float, 2>, 4> cands{{
                    {rw_crop[b * 2 + 0], rw_crop[b * 2 + 1]},
                    {lw_crop[b * 2 + 0], lw_crop[b * 2 + 1]},
                    {re_crop[b * 2 + 0], re_crop[b * 2 + 1]},
                    {le_crop[b * 2 + 0], le_crop[b * 2 + 1]}
                }};
                const std::array<bool, 4> h_ok{
                    hand_valid[b * 2 + 1],
                    hand_valid[b * 2 + 0],
                    hand_valid[b * 2 + 1],
                    hand_valid[b * 2 + 0]
                };

                for (std::size_t k = 0; k < 4; ++k)
                {
                    const bool inv =
                        cands[k][0] < -0.5f || cands[k][0] > 0.5f ||
                        cands[k][1] < -0.5f || cands[k][1] > 0.5f ||
                        !h_ok[k];
                    if (inv)
                    {
                        prompt_pts.data[(b * 4 + k) * 2 + 0] = 0.0f;
                        prompt_pts.data[(b * 4 + k) * 2 + 1] = 0.0f;
                        prompt_labels[b * 4 + k] = -2;
                    }
                    else
                    {
                        prompt_pts.data[(b * 4 + k) * 2 + 0] = std::clamp(cands[k][0] + 0.5f, 0.0f, 1.0f);
                        prompt_pts.data[(b * 4 + k) * 2 + 1] = std::clamp(cands[k][1] + 0.5f, 0.0f, 1.0f);
                        prompt_labels[b * 4 + k] = kBaseLabels[k];
                    }
                }
            }

            const TensorData prev_est{
                {Bi, static_cast<int64_t>(kPreviousEstimateCount)},
                previous_estimate(body_out.decoded)
            };
            body_out = run_branch(
                "body",
                body_features,
                body_batch,
                prompt_pts,
                {Bi, 4},
                prompt_labels,
                prev_est,
                false
            );
        }
        else
        {
            const std::array<std::array<float, 2>, 4> cands{{
                {rw_crop[0], rw_crop[1]},
                {lw_crop[0], lw_crop[1]},
                {re_crop[0], re_crop[1]},
                {le_crop[0], le_crop[1]}
            }};
            const std::array<bool, 4> h_ok{
                hand_valid[1],
                hand_valid[0],
                hand_valid[1],
                hand_valid[0]
            };

            std::vector<float> valid_pts;
            std::vector<int64_t> valid_labels;
            for (std::size_t k = 0; k < 4; ++k)
            {
                if (cands[k][0] > -0.5f && cands[k][0] < 0.5f &&
                    cands[k][1] > -0.5f && cands[k][1] < 0.5f &&
                    h_ok[k])
                {
                    valid_pts.push_back(std::clamp(cands[k][0] + 0.5f, 0.0f, 1.0f));
                    valid_pts.push_back(std::clamp(cands[k][1] + 0.5f, 0.0f, 1.0f));
                    valid_labels.push_back(kBaseLabels[k]);
                }
            }

            if (!valid_labels.empty())
            {
                const int64_t P = static_cast<int64_t>(valid_labels.size());
                const TensorData prompt_pts{{1, P, 2}, std::move(valid_pts)};
                const TensorData prev_est{
                    {1, static_cast<int64_t>(kPreviousEstimateCount)},
                    previous_estimate(body_out.decoded)
                };
                body_out = run_branch(
                    "body",
                    body_features,
                    body_batch,
                    prompt_pts,
                    {1, P},
                    valid_labels,
                    prev_est,
                    false
                );
            }
        }

        // Fusion of body + left/right hand parameters
        std::vector<float> updated_hand(B * kHandPoseCount);
        std::vector<float> updated_scale = body_out.decoded.scale;
        std::vector<float> updated_shape = body_out.decoded.shape;

        for (std::size_t b = 0; b < B; ++b)
        {
            std::copy_n(
                left_out.decoded.hand.data() + b * kHandPoseCount,
                54,
                updated_hand.data() + b * kHandPoseCount
            );
            std::copy_n(
                right_out.decoded.hand.data() + b * kHandPoseCount + 54,
                54,
                updated_hand.data() + b * kHandPoseCount + 54
            );

            updated_scale[b * kScaleParamCount + 9] = left_out.decoded.scale[b * kScaleParamCount + 9];
            updated_scale[b * kScaleParamCount + 8] = right_out.decoded.scale[b * kScaleParamCount + 8];
            for (std::size_t k = 18; k < kScaleParamCount; ++k)
            {
                updated_scale[b * kScaleParamCount + k] = 0.5f * (
                    left_out.decoded.scale[b * kScaleParamCount + k] +
                    right_out.decoded.scale[b * kScaleParamCount + k]
                );
            }
            for (std::size_t k = 40; k < kMhrShapeCoeffCount; ++k)
            {
                updated_shape[b * kMhrShapeCoeffCount + k] = 0.5f * (
                    left_out.decoded.shape[b * kMhrShapeCoeffCount + k] +
                    right_out.decoded.shape[b * kMhrShapeCoeffCount + k]
                );
            }
        }

        timings.body_refine_ms = elapsed_ms(refine_t0);
        const auto final_mhr_t0 = std::chrono::steady_clock::now();
        const auto fk_params = build_mhr_model_parameters(
            mhr_,
            body_out.decoded.global_rot,
            body_out.decoded.body_pose,
            updated_hand,
            updated_scale,
            false
        );
        const auto fk_out = mhr_.forward(
            updated_shape, fk_params.parameters, body_out.decoded.face
        );

        std::vector<float> fk_wrist_zero(B * 2 * 9);
        for (std::size_t b = 0; b < B; ++b)
        {
            const auto low_l = extract_joint_rot(fk_out.joint_rotations, b, 76);
            const auto low_r = extract_joint_rot(fk_out.joint_rotations, b, 40);
            const auto wz_l = mat3_mul(low_l, bind_77);
            const auto wz_r = mat3_mul(low_r, bind_41);
            std::copy_n(wz_l.data(), 9, fk_wrist_zero.data() + (b * 2 + 0) * 9);
            std::copy_n(wz_r.data(), 9, fk_wrist_zero.data() + (b * 2 + 1) * 9);
        }

        const auto fused_local = fused_local_wrist(predicted_wrist, fk_wrist_zero);
        const auto wrist_xzy = fix_wrist_euler(matrix_to_euler_xzy(fused_local));
        const auto angle_diff = rotation_angle_difference(original_local_wrist, fused_local);

        for (std::size_t b = 0; b < B; ++b)
        {
            const bool valid_l = (angle_diff[b * 2 + 0] < 1.4f) && hand_valid[b * 2 + 0];
            const bool valid_r = (angle_diff[b * 2 + 1] < 1.4f) && hand_valid[b * 2 + 1];

            float* bp = body_out.decoded.body_pose.data() + b * kBodyPoseCount;
            if (valid_l)
            {
                bp[41] = wrist_xzy[b * 6 + 0];
                bp[43] = wrist_xzy[b * 6 + 1];
                bp[42] = wrist_xzy[b * 6 + 2];
                std::copy_n(
                    updated_hand.data() + b * kHandPoseCount,
                    54,
                    body_out.decoded.hand.data() + b * kHandPoseCount
                );
                body_out.decoded.scale[b * kScaleParamCount + 9] =
                    updated_scale[b * kScaleParamCount + 9];
            }
            if (valid_r)
            {
                bp[31] = wrist_xzy[b * 6 + 3];
                bp[33] = wrist_xzy[b * 6 + 4];
                bp[32] = wrist_xzy[b * 6 + 5];
                std::copy_n(
                    updated_hand.data() + b * kHandPoseCount + 54,
                    54,
                    body_out.decoded.hand.data() + b * kHandPoseCount + 54
                );
                body_out.decoded.scale[b * kScaleParamCount + 8] =
                    updated_scale[b * kScaleParamCount + 8];
            }

            const int valid_cnt = (valid_l ? 1 : 0) + (valid_r ? 1 : 0);
            if (valid_cnt > 0)
            {
                const float denom = static_cast<float>(valid_cnt) + 1e-8f;
                const float wl = valid_l ? 1.0f : 0.0f;
                const float wr = valid_r ? 1.0f : 0.0f;

                for (std::size_t k = 18; k < kScaleParamCount; ++k)
                {
                    body_out.decoded.scale[b * kScaleParamCount + k] =
                        (left_out.decoded.scale[b * kScaleParamCount + k] * wl +
                         right_out.decoded.scale[b * kScaleParamCount + k] * wr) / denom;
                }
                for (std::size_t k = 40; k < kMhrShapeCoeffCount; ++k)
                {
                    body_out.decoded.shape[b * kMhrShapeCoeffCount + k] =
                        (left_out.decoded.shape[b * kMhrShapeCoeffCount + k] * wl +
                         right_out.decoded.shape[b * kMhrShapeCoeffCount + k] * wr) / denom;
                }
            }
        }

        const auto final_params = build_mhr_model_parameters(
            mhr_,
            body_out.decoded.global_rot,
            body_out.decoded.body_pose,
            body_out.decoded.hand,
            body_out.decoded.scale,
            false
        );
        const auto final_geometry = mhr_.forward(
            body_out.decoded.shape, final_params.parameters, body_out.decoded.face
        ).camera_space();

        // Project final 3D keypoints -> 2D using body_batch intrinsics and pred_cam_t
        std::vector<float> final_kp2d(B * kMhrKeypointCount * 2);
        for (std::size_t b = 0; b < B; ++b)
        {
            const float* k = body_batch.camera_intrinsics.data() + b * 9;
            const float tx = body_out.projection.pred_cam_t[b * 3 + 0];
            const float ty = body_out.projection.pred_cam_t[b * 3 + 1];
            const float tz = body_out.projection.pred_cam_t[b * 3 + 2];
            const float* kp3 = final_geometry.keypoints.data() + b * kMhrKeypointCount * 3;
            float* kp2 = final_kp2d.data() + b * kMhrKeypointCount * 2;

            for (std::size_t p = 0; p < kMhrKeypointCount; ++p)
            {
                const float X = kp3[p * 3 + 0] + tx;
                const float Y = kp3[p * 3 + 1] + ty;
                const float Z = kp3[p * 3 + 2] + tz;
                const float nx = X / Z;
                const float ny = Y / Z;
                kp2[p * 2 + 0] = k[0] * nx + k[1] * ny + k[2];
                kp2[p * 2 + 1] = k[3] * nx + k[4] * ny + k[5];
            }
        }

        BodyPoseOutput out;
        out.batch_size = B;
        out.pred_keypoints_3d = final_geometry.keypoints;
        out.pred_keypoints_2d = std::move(final_kp2d);
        out.pred_cam_t = std::move(body_out.projection.pred_cam_t);
        out.focal_length = std::move(body_out.projection.focal_length);
        out.global_rot = std::move(body_out.decoded.global_rot);
        out.scale_params = std::move(body_out.decoded.scale);
        out.pred_joint_coords = final_geometry.joint_coords;
        // Preserve parity_report.json contract on pred_global_rots while providing fused rotations for retargeting
        out.pred_global_rots = std::move(body_out.decoded.joint_global_rots);
        out.pred_fused_global_rots = final_geometry.joint_rotations;
        timings.final_mhr_ms = elapsed_ms(final_mhr_t0);
        timings.total_ms = crop_ms + elapsed_ms(t0);
        out.pred_vertices = final_geometry.vertices;
        out.face_expression = std::move(body_out.decoded.face_coeffs);
        out.timings = timings;
        return out;
    }

    BodyPoseOutput BodyRunner::run(
        std::span<const std::uint8_t> image_rgb,
        std::size_t height,
        std::size_t width,
        std::span<const float> bboxes_xyxy,
        std::optional<std::span<const float>> camera_intrinsics
    )
    {
        if (bboxes_xyxy.empty())
            return BodyPoseOutput{};

        const auto crop_t0 = std::chrono::steady_clock::now();
        const auto body_batch = inference::prepare_crop_batch(
            image_rgb, height, width, bboxes_xyxy, 1.25f, camera_intrinsics
        );
        const double crop_ms = elapsed_ms(crop_t0);

        return include_hands_
            ? run_full_hand(image_rgb, height, width, body_batch, crop_ms)
            : run_body_only(body_batch, crop_ms);
    }
}
