#include "sam3d/body_runner.hpp"
#include "sam3d/file_integrity.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    // Minimal ONNX protobuf writer (IR v9, opset 20) using Constant nodes
    void write_varint(std::vector<std::uint8_t>& buf, std::uint64_t v)
    {
        while (v >= 0x80u)
        {
            buf.push_back(static_cast<std::uint8_t>((v & 0x7Fu) | 0x80u));
            v >>= 7;
        }
        buf.push_back(static_cast<std::uint8_t>(v));
    }

    void write_tag(std::vector<std::uint8_t>& buf, std::uint32_t field, std::uint32_t wire)
    {
        write_varint(buf, (static_cast<std::uint64_t>(field) << 3) | wire);
    }

    void write_bytes_field(
        std::vector<std::uint8_t>& buf,
        std::uint32_t field,
        const std::vector<std::uint8_t>& bytes
    )
    {
        write_tag(buf, field, 2);
        write_varint(buf, bytes.size());
        buf.insert(buf.end(), bytes.begin(), bytes.end());
    }

    void write_str_field(
        std::vector<std::uint8_t>& buf,
        std::uint32_t field,
        const std::string& s
    )
    {
        write_tag(buf, field, 2);
        write_varint(buf, s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }

    struct TensorSpec
    {
        std::string name;
        int elem_type;  // 1=FLOAT, 7=INT64, 10=FLOAT16
        std::vector<int64_t> dims;
        std::vector<std::uint8_t> raw_data;
    };

    std::vector<std::uint8_t> make_value_info(const TensorSpec& ts)
    {
        std::vector<std::uint8_t> shape;
        for (const int64_t d : ts.dims)
        {
            std::vector<std::uint8_t> dim;
            write_tag(dim, 1, 0);
            write_varint(dim, static_cast<std::uint64_t>(d));
            write_bytes_field(shape, 1, dim);
        }

        std::vector<std::uint8_t> tensor_type;
        write_tag(tensor_type, 1, 0);
        write_varint(tensor_type, static_cast<std::uint64_t>(ts.elem_type));
        write_bytes_field(tensor_type, 2, shape);

        std::vector<std::uint8_t> type_proto;
        write_bytes_field(type_proto, 1, tensor_type);

        std::vector<std::uint8_t> vi;
        write_str_field(vi, 1, ts.name);
        write_bytes_field(vi, 2, type_proto);
        return vi;
    }

    std::vector<std::uint8_t> make_constant_node(const TensorSpec& out)
    {
        std::vector<std::uint8_t> tensor;
        for (const int64_t d : out.dims)
        {
            write_tag(tensor, 1, 0);
            write_varint(tensor, static_cast<std::uint64_t>(d));
        }
        write_tag(tensor, 2, 0);
        write_varint(tensor, static_cast<std::uint64_t>(out.elem_type));
        write_bytes_field(tensor, 9, out.raw_data);

        std::vector<std::uint8_t> attr;
        write_str_field(attr, 1, "value");
        write_bytes_field(attr, 5, tensor);
        write_tag(attr, 20, 0);
        write_varint(attr, 4);  // AttributeType::TENSOR

        std::vector<std::uint8_t> node;
        write_str_field(node, 2, out.name);
        write_str_field(node, 4, "Constant");
        write_bytes_field(node, 5, attr);
        return node;
    }

    void write_onnx_model(
        const std::filesystem::path& path,
        const std::vector<TensorSpec>& inputs,
        const std::vector<TensorSpec>& outputs
    )
    {
        std::vector<std::uint8_t> graph;
        for (const auto& out : outputs)
            write_bytes_field(graph, 1, make_constant_node(out));
        write_str_field(graph, 2, "dummy_graph");
        for (const auto& in : inputs)
            write_bytes_field(graph, 11, make_value_info(in));
        for (const auto& out : outputs)
            write_bytes_field(graph, 12, make_value_info(out));

        std::vector<std::uint8_t> opset;
        write_tag(opset, 2, 0);
        write_varint(opset, 20);

        std::vector<std::uint8_t> model;
        write_tag(model, 1, 0);
        write_varint(model, 9);
        write_bytes_field(model, 7, graph);
        write_bytes_field(model, 8, opset);

        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(model.size()));
    }

    std::vector<std::uint8_t> float_zeros(std::size_t count)
    {
        return std::vector<std::uint8_t>(count * sizeof(float), 0);
    }

    std::vector<std::uint8_t> float_bytes(const std::vector<float>& vals)
    {
        std::vector<std::uint8_t> bytes(vals.size() * sizeof(float));
        std::memcpy(bytes.data(), vals.data(), bytes.size());
        return bytes;
    }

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

    void write_dummy_mhr(const std::filesystem::path& dir)
    {
        {
            std::ofstream out(dir / "body_model.lbs", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                sam3d::kLbsMagic, sam3d::kLbsVersion,
                sam3d::kMhrJointCount, sam3d::kMhrSkinEntryCount,
                sam3d::kMhrVertexCount, sam3d::kMhrShapeCoeffCount,
                sam3d::kMhrFaceCoeffCount, sam3d::kMhrParameterColumnCount
            });
            write_vec(out, std::vector<float>(
                sam3d::kMhrJointCount * 7 * sam3d::kMhrParameterColumnCount, 0.0f
            ));
            write_vec(out, std::vector<float>(sam3d::kMhrJointCount * 3, 0.0f));
            std::vector<float> prerot(sam3d::kMhrJointCount * 4, 0.0f);
            for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
                prerot[j * 4 + 3] = 1.0f;
            write_vec(out, prerot);
            std::vector<std::int32_t> parents(sam3d::kMhrJointCount, 0);
            parents[0] = -1;
            write_vec(out, parents);
            std::vector<float> inv_bind(sam3d::kMhrJointCount * 8, 0.0f);
            for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
            {
                inv_bind[j * 8 + 6] = 1.0f;
                inv_bind[j * 8 + 7] = 1.0f;
            }
            write_vec(out, inv_bind);
            write_vec(out, std::vector<std::int32_t>(sam3d::kMhrSkinEntryCount, 0));
            write_vec(out, std::vector<float>(sam3d::kMhrSkinEntryCount, 0.0f));
            write_vec(out, std::vector<std::int32_t>(sam3d::kMhrSkinEntryCount, 0));
            write_vec(out, std::vector<float>(sam3d::kMhrVertexCount * 3, 0.0f));
            write_vec(out, std::vector<float>(
                sam3d::kMhrShapeCoeffCount * sam3d::kMhrVertexCount * 3, 0.0f
            ));
            write_vec(out, std::vector<float>(
                sam3d::kMhrFaceCoeffCount * sam3d::kMhrVertexCount * 3, 0.0f
            ));
            write_vec(out, std::vector<float>(68, 0.0f));
            std::vector<float> sc_comp(28 * 68, 0.0f);
            for (std::size_t i = 0; i < 28; ++i)
                sc_comp[i * 68 + i] = 1.0f;
            write_vec(out, sc_comp);
            write_vec(out, std::vector<float>(54, 0.0f));
            write_vec(out, std::vector<float>(54 * 54, 0.0f));
            std::vector<std::int32_t> left_idx(27), right_idx(27);
            std::iota(left_idx.begin(), left_idx.end(), 62);
            std::iota(right_idx.begin(), right_idx.end(), 89);
            write_vec(out, left_idx);
            write_vec(out, right_idx);
        }
        {
            std::ofstream out(dir / "correctives.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                sam3d::kCorrectivesMagic, sam3d::kCorrectivesVersion
            });
            write_vec(out, std::vector<std::int32_t>{
                static_cast<std::int32_t>(sam3d::kMhrJointCount),
                static_cast<std::int32_t>(sam3d::kMhrVertexCount),
                static_cast<std::int32_t>(sam3d::kMhrCorrectiveFeatureCount),
                static_cast<std::int32_t>(sam3d::kMhrCorrectiveHiddenCount),
                static_cast<std::int32_t>(sam3d::kMhrVertexCount * 3),
                0, 0
            });
        }
        {
            std::ofstream out(dir / "keypoint_mapping.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                static_cast<std::uint32_t>(sam3d::kMhrKeypointCount),
                static_cast<std::uint32_t>(sam3d::kMhrVertexCount + sam3d::kMhrJointCount),
                0u
            });
        }
        {
            std::ofstream out(dir / "hand_runtime.bin", std::ios::binary);
            write_vec(out, std::vector<std::uint32_t>{
                sam3d::kHandRuntimeMagic, sam3d::kHandRuntimeVersion,
                static_cast<std::uint32_t>(sam3d::kMhrJointCount),
                static_cast<std::uint32_t>(sam3d::kMhrNonhandParamCount)
            });
            write_vec(out, std::vector<float>(sam3d::kMhrJointCount * 9, 0.0f));
            write_vec(out, std::vector<float>(3, 0.0f));
            write_vec(out, std::vector<float>(3, 0.0f));
            write_vec(out, std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1});
            std::vector<std::int32_t> nonhand(sam3d::kMhrNonhandParamCount);
            std::iota(nonhand.begin(), nonhand.end(), 0);
            write_vec(out, nonhand);
        }
    }

    void write_dummy_bundle(
        const std::filesystem::path& dir,
        const std::filesystem::path& manifest_path,
        bool include_hands = false
    )
    {
        std::filesystem::create_directories(dir);
        write_dummy_mhr(dir);

        // Small synthetic feature shapes (C=4, H=2, W=3, tokens=5, dim=8)
        constexpr int64_t C = 4;
        constexpr int64_t H = 2;
        constexpr int64_t W = 3;
        constexpr int64_t T = 5;
        constexpr int64_t D = 8;

        struct GraphDef
        {
            std::string role;
            std::string filename;
            std::vector<TensorSpec> inputs;
            std::vector<TensorSpec> outputs;
        };

        std::vector<float> raw_mhr_vals(519, 0.0f);
        raw_mhr_vals[0] = 1.0f;
        raw_mhr_vals[4] = 1.0f;
        raw_mhr_vals[311] = 2.5f;  // scale_params[0] = 2.5

        const std::vector<float> raw_cam_vals{-0.5f, 0.2f, -0.1f};

        std::vector<GraphDef> defs;
        defs.push_back({
            "backbone", "vith_backbone_fp16.onnx",
            {{"image", 10, {1, 3, 512, 384}, {}}},
            {{"features", 10, {1, C, H, W}, std::vector<std::uint8_t>(C * H * W * 2, 0)}}
        });
        defs.push_back({
            "token_initializer.body", "token_initializer_body_fp32.onnx",
            {
                {"features", 1, {1, C, H, W}, {}},
                {"condition_info", 1, {1, 3}, {}},
                {"ray_cond", 1, {1, 2, 512, 384}, {}},
                {"prompt_points", 1, {1, 1, 2}, {}},
                {"prompt_labels", 7, {1, 1}, {}},
                {"prev_estimate", 1, {1, 522}, {}},
                {"use_initial_estimate", 7, {1}, {}}
            },
            {
                {"tokens", 1, {1, T, D}, float_zeros(T * D)},
                {"token_pe", 1, {1, T, D}, float_zeros(T * D)},
                {"image_features", 1, {1, C, H, W}, float_zeros(C * H * W)},
                {"image_pe", 1, {1, C, H, W}, float_zeros(C * H * W)}
            }
        });
        for (int i = 0; i < 6; ++i)
        {
            defs.push_back({
                "decoder.body.layer." + std::to_string(i),
                "decoder_body_layer" + std::to_string(i) + "_fp32.onnx",
                {
                    {"tokens", 1, {1, T, D}, {}},
                    {"image_tokens", 1, {1, H * W, C}, {}},
                    {"token_pe", 1, {1, T, D}, {}},
                    {"image_pe", 1, {1, H * W, C}, {}}
                },
                {{"tokens_out", 1, {1, T, D}, float_zeros(T * D)}}
            });
        }
        defs.push_back({
            "decoder.body.final_norm", "decoder_body_final_norm_fp32.onnx",
            {{"tokens", 1, {1, T, D}, {}}},
            {{"normalized_tokens", 1, {1, T, D}, float_zeros(T * D)}}
        });
        defs.push_back({
            "raw_head.body", "raw_head_body_fp32.onnx",
            {{"pose_token", 1, {1, D}, {}}},
            {
                {"raw_mhr_parameters", 1, {1, 519}, float_bytes(raw_mhr_vals)},
                {"raw_camera", 1, {1, 3}, float_bytes(raw_cam_vals)}
            }
        });
        defs.push_back({
            "keypoint_updater.body", "keypoint_updater_body_fp32.onnx",
            {
                {"tokens", 1, {1, T, D}, {}},
                {"token_pe", 1, {1, T, D}, {}},
                {"image_features", 1, {1, C, H, W}, {}},
                {"keypoints_2d_crop", 1, {1, 70, 2}, {}},
                {"keypoint_depth", 1, {1, 70}, {}},
                {"keypoints_3d", 1, {1, 70, 3}, {}}
            },
            {
                {"updated_tokens", 1, {1, T, D}, float_zeros(T * D)},
                {"updated_token_pe", 1, {1, T, D}, float_zeros(T * D)}
            }
        });

        if (include_hands)
        {
            defs.push_back({
                "token_initializer.hand", "token_initializer_hand_fp32.onnx",
                {
                    {"features", 1, {1, C, H, W}, {}},
                    {"condition_info", 1, {1, 3}, {}},
                    {"ray_cond", 1, {1, 2, 512, 384}, {}},
                    {"prompt_points", 1, {1, 1, 2}, {}},
                    {"prompt_labels", 7, {1, 1}, {}},
                    {"prev_estimate", 1, {1, 522}, {}},
                    {"use_initial_estimate", 7, {1}, {}}
                },
                {
                    {"tokens", 1, {1, T, D}, float_zeros(T * D)},
                    {"token_pe", 1, {1, T, D}, float_zeros(T * D)},
                    {"image_features", 1, {1, C, H, W}, float_zeros(C * H * W)},
                    {"image_pe", 1, {1, C, H, W}, float_zeros(C * H * W)}
                }
            });
            for (int i = 0; i < 6; ++i)
            {
                defs.push_back({
                    "decoder.hand.layer." + std::to_string(i),
                    "decoder_hand_layer" + std::to_string(i) + "_fp32.onnx",
                    {
                        {"tokens", 1, {1, T, D}, {}},
                        {"image_tokens", 1, {1, H * W, C}, {}},
                        {"token_pe", 1, {1, T, D}, {}},
                        {"image_pe", 1, {1, H * W, C}, {}}
                    },
                    {{"tokens_out", 1, {1, T, D}, float_zeros(T * D)}}
                });
            }
            defs.push_back({
                "decoder.hand.final_norm", "decoder_hand_final_norm_fp32.onnx",
                {{"tokens", 1, {1, T, D}, {}}},
                {{"normalized_tokens", 1, {1, T, D}, float_zeros(T * D)}}
            });
            defs.push_back({
                "raw_head.hand", "raw_head_hand_fp32.onnx",
                {{"pose_token", 1, {1, D}, {}}},
                {
                    {"raw_mhr_parameters", 1, {1, 519}, float_bytes(raw_mhr_vals)},
                    {"raw_camera", 1, {1, 3}, float_bytes(raw_cam_vals)}
                }
            });
            defs.push_back({
                "keypoint_updater.hand", "keypoint_updater_hand_fp32.onnx",
                {
                    {"tokens", 1, {1, T, D}, {}},
                    {"token_pe", 1, {1, T, D}, {}},
                    {"image_features", 1, {1, C, H, W}, {}},
                    {"keypoints_2d_crop", 1, {1, 70, 2}, {}},
                    {"keypoint_depth", 1, {1, 70}, {}},
                    {"keypoints_3d", 1, {1, 70, 3}, {}}
                },
                {
                    {"updated_tokens", 1, {1, T, D}, float_zeros(T * D)},
                    {"updated_token_pe", 1, {1, T, D}, float_zeros(T * D)}
                }
            });
            std::vector<float> hand_box_vals{0.5f, 0.5f, 0.25f, 0.25f, 0.5f, 0.5f, 0.25f, 0.25f};
            defs.push_back({
                "hand_box_head", "hand_box_head_fp32.onnx",
                {{"hand_tokens", 1, {1, 2, D}, {}}},
                {{"hand_boxes", 1, {1, 2, 4}, float_bytes(hand_box_vals)}}
            });
        }

        nlohmann::json root;
        root["schema_version"] = 1;
        root["contract"] = "vision-to-pose.sam3d.raw.v1";
        root["model_revision"] = "test-rev";
        root["precision"] = "mixed-fp16-fp32";
        root["runner"] = "onnxruntime.split_numpy.v1";
        root["variant"] = "VITH";
        root["neutral_rotations"] = nlohmann::json::object();

        nlohmann::json graphs_json = nlohmann::json::array();
        for (const auto& def : defs)
        {
            const auto out_path = dir / def.filename;
            write_onnx_model(out_path, def.inputs, def.outputs);

            nlohmann::json in_map = nlohmann::json::object();
            for (const auto& i : def.inputs) in_map[i.name] = i.name;
            nlohmann::json out_map = nlohmann::json::object();
            for (const auto& o : def.outputs) out_map[o.name] = o.name;

            graphs_json.push_back({
                {"role", def.role},
                {"path", def.filename},
                {"bytes", std::filesystem::file_size(out_path)},
                {"sha256", sam3d::sha256_file(out_path)},
                {"inputs", in_map},
                {"outputs", out_map}
            });
        }
        root["graphs"] = graphs_json;

        nlohmann::json artifacts_json = nlohmann::json::array();
        for (const auto& name : sam3d::required_artifact_names())
        {
            const auto ap = dir / name;
            artifacts_json.push_back({
                {"path", name},
                {"bytes", std::filesystem::file_size(ap)},
                {"sha256", sam3d::sha256_file(ap)}
            });
        }
        root["artifacts"] = artifacts_json;

        std::ofstream mf(manifest_path);
        mf << root.dump(2);
    }
}

int main(int argc, char** argv)
{
    const auto temp_dir =
        std::filesystem::temp_directory_path() / "sam3d_body_runner_test";

    try
    {
        if (argc == 3 || argc == 4)
        {
            const bool hands = (argc == 4 && std::string(argv[3]) == "--hands");
            if (argc == 4 && !hands)
                throw std::runtime_error("Usage: body_runner_test <bundle_root> <manifest.json> [--hands]");

            sam3d::BodyRunnerConfig cfg;
            cfg.preferred_provider = inference::ExecutionProvider::CUDA;
            cfg.allow_cpu_fallback = true;
            cfg.include_hands = hands;
            auto runner = sam3d::BodyRunner::load(argv[1], argv[2], cfg);
            std::vector<std::uint8_t> img(128 * 128 * 3, 128);
            std::vector<float> box{10.0f, 10.0f, 118.0f, 118.0f};
            const auto out = runner.run(img, 128, 128, box);
            if (out.timings.total_ms <= 0.0)
                throw std::runtime_error("Expected positive BodyRunTimings");

            if (out.batch_size != 1 || out.pred_keypoints_3d.size() != 70 * 3 ||
                out.pred_fused_global_rots.size() != 127 * 9)
                throw std::runtime_error("Unexpected real runner output shape");
            std::cout << "Real BodyRunner smoke test passed (hands=" << (hands ? "on" : "off")
                      << ", provider=" << inference::provider_name(runner.active_provider())
                      << ", total_ms=" << out.timings.total_ms << ")" << std::endl;
            return 0;
        }

        std::filesystem::remove_all(temp_dir);
        const auto manifest_path = temp_dir / "manifest.json";
        write_dummy_bundle(temp_dir, manifest_path);

        sam3d::BodyRunnerConfig cfg;
        cfg.preferred_provider = inference::ExecutionProvider::CUDA;
        cfg.allow_cpu_fallback = true;
        cfg.verify_integrity = true;

        auto runner = sam3d::BodyRunner::load(temp_dir, manifest_path, cfg);
        if (inference::is_provider_available(inference::ExecutionProvider::CUDA))
        {
            if (runner.active_provider() != inference::ExecutionProvider::CUDA ||
                runner.fell_back_to_cpu())
            {
                throw std::runtime_error("Expected CUDA provider on CUDA-enabled bundle");
            }
        }
        else if (runner.active_provider() != inference::ExecutionProvider::CPU ||
                 !runner.fell_back_to_cpu())
        {
            throw std::runtime_error("Expected GPU-to-CPU fallback on dummy bundle");
        }

        // Always verify unavailable-provider fallback across all builds
        const auto unavailable_ep = !inference::is_provider_available(inference::ExecutionProvider::DirectML)
            ? inference::ExecutionProvider::DirectML
            : inference::ExecutionProvider::CoreML;
        if (!inference::is_provider_available(unavailable_ep))
        {
            sam3d::BodyRunnerConfig fb_cfg;
            fb_cfg.preferred_provider = unavailable_ep;
            fb_cfg.allow_cpu_fallback = true;
            fb_cfg.verify_integrity = true;
            auto fb_runner = sam3d::BodyRunner::load(temp_dir, manifest_path, fb_cfg);
            if (fb_runner.active_provider() != inference::ExecutionProvider::CPU ||
                !fb_runner.fell_back_to_cpu())
            {
                throw std::runtime_error("Expected unavailable provider to fall back to CPU");
            }
        }

        // Empty bbox check
        std::vector<std::uint8_t> img(100 * 200 * 3, 120);
        const auto empty_out = runner.run(img, 100, 200, {});
        if (empty_out.batch_size != 0 || !empty_out.pred_keypoints_3d.empty())
            throw std::runtime_error("Expected empty output for empty bboxes");

        // Full body-only pass
        const std::vector<float> box{25.0f, 0.0f, 175.0f, 100.0f};
        const auto out = runner.run(img, 100, 200, box);
        if (out.batch_size != 1 ||
            out.pred_keypoints_3d.size() != 70 * 3 ||
            out.pred_keypoints_2d.size() != 70 * 2 ||
            out.pred_cam_t.size() != 3 ||
            out.focal_length.size() != 1 ||
            out.global_rot.size() != 3 ||
            out.scale_params.size() != 28 ||
            out.pred_joint_coords.size() != 127 * 3 ||
            out.pred_global_rots.size() != 127 * 3 * 3)
        {
            throw std::runtime_error("Unexpected BodyPoseOutput buffer sizes");
        }

        if (std::abs(out.scale_params[0] - 2.5f) > 1e-4f ||
            std::abs(out.pred_cam_t[0] - 0.2f) > 1e-4f ||
            std::abs(out.pred_cam_t[1] - 0.1f) > 1e-4f)
        {
            throw std::runtime_error("Unexpected BodyPoseOutput values");
        }

        std::filesystem::remove_all(temp_dir);

        // Full 22-graph test with include_hands = true
        const auto full_dir = temp_dir / "full";
        const auto full_manifest = full_dir / "manifest.json";
        write_dummy_bundle(full_dir, full_manifest, true);

        sam3d::BodyRunnerConfig full_cfg;
        full_cfg.include_hands = true;
        full_cfg.verify_integrity = true;
        auto full_runner = sam3d::BodyRunner::load(full_dir, full_manifest, full_cfg);
        if (!full_runner.includes_hands())
            throw std::runtime_error("Expected includes_hands() == true");
        const auto full_out = full_runner.run(img, 100, 200, box);
        if (full_out.batch_size != 1 ||
            full_out.pred_keypoints_3d.size() != 70 * 3 ||
            full_out.pred_global_rots.size() != 127 * 9 ||
            full_out.pred_fused_global_rots.size() != 127 * 9)
        {
            throw std::runtime_error("Unexpected full-hand BodyPoseOutput shape");
        }

        std::filesystem::remove_all(temp_dir);
        std::cout << "BodyRunner tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::filesystem::remove_all(temp_dir);
        std::cerr << "BodyRunner test failed: " << error.what() << std::endl;
        return 1;
    }
}
