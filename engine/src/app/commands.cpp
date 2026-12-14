#include "app/commands.hpp"

#include "face/face_constants.hpp"
#include "face/face_pipeline.hpp"
#include "inference/image_io.hpp"
#include "inference/person_detector.hpp"
#include "retargeting/default_rig/default_rig_retargeter.hpp"
#include "sam3d/body_runner.hpp"
#include "sam3d/file_integrity.hpp"
#include "sam3d/mhr70_skeleton.hpp"
#include "sam3d/model_manifest.hpp"

#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace app
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        double elapsed_ms(Clock::time_point start)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        // Hard caps for the worker protocol.  A request line and the image it
        // carries may not exceed these, so a malformed or hostile client
        // cannot make the worker buffer or allocate without bound.
        constexpr std::size_t kMaxRequestLineBytes = 16u * 1024u * 1024u;  // 16 MiB
        constexpr std::size_t kMaxImageB64Chars = 12u * 1024u * 1024u;     // 12 MiB of base64

        void write_text_file(const std::filesystem::path& path, const std::string& text)
        {
            if (path == "-")
            {
                std::cout << text;
                return;
            }

            if (path.has_parent_path())
                std::filesystem::create_directories(path.parent_path());

            std::ofstream stream(path);
            if (!stream)
                throw std::runtime_error("Cannot write to " + path.string());
            stream << text;
        }

        nlohmann::json vec_to_2d(const std::vector<float>& data, std::size_t rows, std::size_t cols)
        {
            nlohmann::json array = nlohmann::json::array();
            for (std::size_t r = 0; r < rows; ++r)
            {
                nlohmann::json row = nlohmann::json::array();
                for (std::size_t c = 0; c < cols; ++c)
                    row.push_back(data[r * cols + c]);
                array.push_back(std::move(row));
            }
            return array;
        }

        nlohmann::json vec_to_3d(
            const std::vector<float>& data,
            std::size_t d0,
            std::size_t d1,
            std::size_t d2
        )
        {
            nlohmann::json array = nlohmann::json::array();
            for (std::size_t i = 0; i < d0; ++i)
            {
                nlohmann::json plane = nlohmann::json::array();
                for (std::size_t j = 0; j < d1; ++j)
                {
                    nlohmann::json row = nlohmann::json::array();
                    for (std::size_t k = 0; k < d2; ++k)
                        row.push_back(data[(i * d1 + j) * d2 + k]);
                    plane.push_back(std::move(row));
                }
                array.push_back(std::move(plane));
            }
            return array;
        }

        nlohmann::json vec_to_4d(
            const std::vector<float>& data,
            std::size_t d0,
            std::size_t d1,
            std::size_t d2,
            std::size_t d3
        )
        {
            nlohmann::json array = nlohmann::json::array();
            for (std::size_t i = 0; i < d0; ++i)
            {
                nlohmann::json plane = nlohmann::json::array();
                for (std::size_t j = 0; j < d1; ++j)
                {
                    nlohmann::json row = nlohmann::json::array();
                    for (std::size_t k = 0; k < d2; ++k)
                    {
                        nlohmann::json cell = nlohmann::json::array();
                        for (std::size_t l = 0; l < d3; ++l)
                            cell.push_back(data[((i * d1 + j) * d2 + k) * d3 + l]);
                        row.push_back(std::move(cell));
                    }
                    plane.push_back(std::move(row));
                }
                array.push_back(std::move(plane));
            }
            return array;
        }

        nlohmann::json face_results_to_json(
            const std::vector<face::FaceResult>& results,
            bool include_landmarks
        )
        {
            nlohmann::json array = nlohmann::json::array();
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
                nlohmann::json scores = nlohmann::json::array();
                for (std::size_t i = 0; i < face::kBlendshapeCount; ++i)
                {
                    blendshapes[face::kBlendshapeNames[i]] = result.blendshapes[i];
                    scores.push_back(result.blendshapes[i]);
                }
                entry["blendshapes"] = std::move(blendshapes);
                entry["blendshape_scores"] = std::move(scores);

                if (include_landmarks)
                {
                    nlohmann::json landmarks = nlohmann::json::array();
                    for (std::size_t i = 0; i < face::kFaceLandmarkCount; ++i)
                    {
                        landmarks.push_back(nlohmann::json::array({
                            result.landmarks[i * 3 + 0],
                            result.landmarks[i * 3 + 1],
                            result.landmarks[i * 3 + 2]}));
                    }
                    entry["landmarks"] = std::move(landmarks);
                }

                array.push_back(std::move(entry));
            }
            return array;
        }

        // -----------------------------------------------------------------
        // Shared inference engine: the persistent worker loads the models
        // once before its request loop, the one-shot --infer command lets
        // the first infer() call load them.  Both run the exact same
        // request path afterwards.
        // -----------------------------------------------------------------

        // Rejects embedded NUL bytes (which would truncate the path a native
        // open() sees) and canonicalizes the path so that `.` / `..` and
        // symlink components cannot smuggle a different file past validation.
        std::filesystem::path validated_image_path(const std::string& raw)
        {
            if (raw.find('\0') != std::string::npos)
                throw std::runtime_error("image_path contains an embedded NUL byte");
            if (raw.empty())
                return {};

            const std::filesystem::path path(raw);
            std::error_code error;
            const std::filesystem::path canonical =
                std::filesystem::weakly_canonical(path, error);
            return error ? path : canonical;
        }

        // Copies the pinned byte sizes and SHA-256 digests of the face bundle
        // from ``<model_dir>/manifest.json`` into the pipeline config, so the
        // landmarker sessions are integrity checked like the body models.
        void apply_face_manifest_expectations(
            face::FacePipelineConfig& config,
            const std::filesystem::path& model_dir
        )
        {
            const std::filesystem::path manifest_path = model_dir / "manifest.json";
            std::ifstream file(manifest_path);
            if (!file)
                throw std::runtime_error(
                    "Cannot open face manifest: " + manifest_path.string()
                );

            nlohmann::json root;
            file >> root;

            if (!root.contains("files") || !root["files"].is_array())
                throw std::runtime_error("Face manifest has no files array");

            for (const auto& item : root["files"])
            {
                const std::string role = item.at("role").get<std::string>();
                const std::uint64_t bytes = item.at("bytes").get<std::uint64_t>();
                const std::string sha256 = item.at("sha256").get<std::string>();

                if (role == "face_detector")
                {
                    config.expected_detector_bytes = bytes;
                    config.expected_detector_sha256 = sha256;
                }
                else if (role == "face_landmarks")
                {
                    config.expected_landmark_bytes = bytes;
                    config.expected_landmark_sha256 = sha256;
                }
                else if (role == "face_blendshapes")
                {
                    config.expected_blendshape_bytes = bytes;
                    config.expected_blendshape_sha256 = sha256;
                }
            }
        }

        std::vector<std::uint8_t> decode_base64(const std::string& text)
        {
            static const char* kAlphabet =
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

            std::array<int, 256> table{};
            table.fill(-1);
            for (int i = 0; i < 64; ++i)
                table[static_cast<unsigned char>(kAlphabet[i])] = i;

            if (text.size() > kMaxImageB64Chars)
                throw std::runtime_error(
                    "image_b64 exceeds the " + std::to_string(kMaxImageB64Chars) +
                    " byte limit"
                );

            std::vector<std::uint8_t> out;
            out.reserve(text.size() / 4 * 3 + 3);

            std::uint32_t acc = 0;
            int bits = 0;
            int padding = 0;
            for (const unsigned char c : text)
            {
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
                    continue;
                if (c == '=')
                {
                    ++padding;
                    if (padding > 2)
                        throw std::runtime_error("invalid base64 padding in image_b64");
                    continue;
                }
                if (padding > 0)
                    throw std::runtime_error("unexpected base64 data after padding in image_b64");

                const int digit = table[c];
                if (digit < 0)
                    throw std::runtime_error("invalid base64 character in image_b64");

                acc = ((acc << 6) | static_cast<std::uint32_t>(digit)) & 0xFFFu;
                bits += 6;
                if (bits >= 8)
                {
                    bits -= 8;
                    out.push_back(static_cast<std::uint8_t>((acc >> bits) & 0xFFu));
                }
            }
            if (bits == 6 || (padding == 1 && bits != 2) || (padding == 2 && bits != 4))
                throw std::runtime_error("truncated base64 payload in image_b64");
            return out;
        }

        struct InferRequest
        {
            std::filesystem::path image_path;  // used when image_b64 is empty
            std::string image_b64;             // base64 of the encoded image
            std::vector<float> bboxes;         // empty: run the detector
            std::optional<bool> face;          // nullopt: follow --face
            bool mask_offscreen = false;
            bool pose = false;                 // build the default-rig pose document
        };

        struct InferTimings
        {
            double image_load_ms = 0.0;
            double det_load_ms = 0.0;
            double det_infer_ms = 0.0;
            double runner_load_ms = 0.0;
            double retarget_ms = 0.0;
            sam3d::BodyRunTimings frame{};
        };

        struct InferOutcome
        {
            std::size_t batch_size = 0;
            nlohmann::json output;  // document written by `--infer --out`
            nlohmann::json pose;    // default rig pose (null if unused)
            InferTimings timings;
        };

        struct FaceTimings
        {
            double image_load_ms = 0.0;
            double pipeline_load_ms = 0.0;
            double infer_ms = 0.0;
        };

        struct FaceOutcome
        {
            nlohmann::json document;  // same schema as the one-shot --face
            FaceTimings timings;
        };

        class InferEngine
        {
        public:
            explicit InferEngine(const Options& options) : options_(options) {}

            // The body and face models are loaded on demand, so the worker
            // can start instantly and serve a face-only workflow without
            // ever touching the ViT-H body runner.  A worker that was
            // started for pose inference can serve the first face request by
            // loading only these three ONNX sessions; every later request
            // reuses them.
            void load_face()
            {
                if (face_pipeline_)
                    return;

                face::FacePipelineConfig face_config;
                face_config.preferred_provider = options_.provider;
                face_config.allow_cpu_fallback = !options_.strict_provider;
                face_config.min_detection_confidence = options_.face_min_confidence;
                if (options_.verify_integrity)
                    apply_face_manifest_expectations(face_config, options_.face_models);
                face_pipeline_.emplace(
                    face::FacePipeline::load(options_.face_models, face_config)
                );
            }

            void load_body()
            {
                if (body_loaded_)
                    return;

                if (options_.use_detector && options_.bboxes.empty())
                {
                    inference::DetectorConfig detector_config;
                    detector_config.preferred_provider = options_.provider;
                    detector_config.allow_cpu_fallback = !options_.strict_provider;
                    detector_config.backend_config.device_id = options_.device_id;
                    detector_config.backend_config.intra_op_num_threads = options_.threads;
                    detector_config.score_threshold = options_.detector_score;
                    detector_config.nms_threshold = options_.detector_nms;
                    detector_config.max_detections = options_.max_people;

                    const auto t0 = Clock::now();
                    detector_.emplace(inference::PersonDetector::load_from_manifest(
                        options_.detector_manifest, detector_config
                    ));
                    load_timings_.det_load_ms = elapsed_ms(t0);

                    if (detector_->fell_back_to_cpu())
                        std::cerr << "Warning (detector): " << detector_->fallback_reason()
                                  << " -> falling back to CPU\n";
                }

                sam3d::BodyRunnerConfig body_config;
                body_config.preferred_provider = options_.provider;
                body_config.allow_cpu_fallback = !options_.strict_provider;
                body_config.backend_config.device_id = options_.device_id;
                body_config.backend_config.intra_op_num_threads = options_.threads;
                body_config.verify_integrity = options_.verify_integrity;
                body_config.include_hands = options_.include_hands;

                const auto t1 = Clock::now();
                runner_.emplace(sam3d::BodyRunner::load(
                    options_.bundle_root, options_.manifest_path, body_config
                ));
                load_timings_.runner_load_ms = elapsed_ms(t1);

                if (runner_->fell_back_to_cpu())
                {
                    std::cerr << "Warning: " << runner_->fallback_reason()
                              << " -> falling back to CPU\n";
                }

                // Only reached when every session loaded, so a failed load
                // can be retried by the next request instead of leaving the
                // engine half-initialised.
                body_loaded_ = true;
            }

            // The Engine panel drives the worker model by model: `preload`
            // with a target loads one or both, `unload` frees the matching
            // sessions while the process keeps running, and every response
            // reports which models are still resident.  Freeing the sessions
            // returns the VRAM/RAM immediately, unlike `shutdown`.
            bool body_loaded() const noexcept { return body_loaded_; }
            bool face_loaded() const noexcept { return face_pipeline_.has_value(); }

            void unload_body() noexcept
            {
                runner_.reset();
                // The YOLOX detector is only ever used by the body branch, so
                // it is released with it instead of pinning its own VRAM.
                detector_.reset();
                body_loaded_ = false;
            }

            void unload_face() noexcept
            {
                face_pipeline_.reset();
            }

            inference::ExecutionProvider active_provider() const noexcept
            {
                return runner_ ? runner_->active_provider()
                               : inference::ExecutionProvider::CPU;
            }

            bool includes_hands() const noexcept
            {
                return runner_ && runner_->includes_hands();
            }

            InferOutcome infer(const InferRequest& request)
            {
                const auto t_img = Clock::now();
                const inference::RgbImage image = request.image_b64.empty()
                    ? inference::load_image(request.image_path)
                    : inference::load_image_from_memory(
                          decode_base64(request.image_b64), "image_b64");
                const double image_load_ms = elapsed_ms(t_img);

                // Reached on the first call by the one-shot command, which
                // keeps its original ordering: image first, models second.
                load_body();

                // A worker started for pose inference can still serve a
                // request that asks for the face branch; the face sessions
                // load here on first use.
                const bool want_face = request.face.value_or(options_.run_face);
                if (want_face)
                    load_face();

                InferOutcome outcome;
                outcome.timings.image_load_ms = image_load_ms;
                outcome.timings.det_load_ms = load_timings_.det_load_ms;
                outcome.timings.runner_load_ms = load_timings_.runner_load_ms;

                std::vector<float> bboxes = request.bboxes;
                std::vector<float> det_scores;

                if (bboxes.empty() && detector_)
                {
                    const auto t_det = Clock::now();
                    const auto detections =
                        detector_->detect(image.pixels, image.height, image.width);
                    outcome.timings.det_infer_ms = elapsed_ms(t_det);

                    for (const auto& detection : detections)
                    {
                        bboxes.insert(
                            bboxes.end(),
                            {detection.x1, detection.y1, detection.x2, detection.y2}
                        );
                        det_scores.push_back(detection.score);
                    }
                    std::cerr << "Detector found " << detections.size() << " person(s)\n";
                }
                else if (bboxes.empty())
                {
                    bboxes = {
                        0.0f, 0.0f,
                        static_cast<float>(image.width),
                        static_cast<float>(image.height)
                    };
                    det_scores = {1.0f};
                }
                else
                {
                    det_scores.assign(bboxes.size() / 4, 1.0f);
                }

                const sam3d::BodyPoseOutput result =
                    runner_->run(image.pixels, image.height, image.width, bboxes);
                outcome.batch_size = result.batch_size;
                outcome.timings.frame = result.timings;

                nlohmann::json& output = outcome.output;
                output["model_revision"] = runner_->manifest().model_revision;
                output["active_provider"] = inference::provider_name(runner_->active_provider());
                output["fell_back_to_cpu"] = runner_->fell_back_to_cpu();
                output["fallback_reason"] = runner_->fallback_reason();
                output["batch_size"] = result.batch_size;
                output["include_hands"] = runner_->includes_hands();

                nlohmann::json detections_json = nlohmann::json::array();
                for (std::size_t b = 0; b < result.batch_size; ++b)
                {
                    detections_json.push_back({
                        {"person_index", b},
                        {"bbox_xyxy", {
                            bboxes[b * 4 + 0], bboxes[b * 4 + 1],
                            bboxes[b * 4 + 2], bboxes[b * 4 + 3]
                        }},
                        {"score", b < det_scores.size() ? det_scores[b] : 1.0f}});
                }
                output["detections"] = std::move(detections_json);

                output["pred_keypoints_3d"] = vec_to_3d(result.pred_keypoints_3d, result.batch_size, 70, 3);
                output["pred_keypoints_2d"] = vec_to_3d(result.pred_keypoints_2d, result.batch_size, 70, 2);

                // Static MHR-70 metadata plus a derived per-joint confidence
                // for the Blender skeleton overlay: the model itself has no
                // confidence tensor, so the score comes from depth sign,
                // image/bbox margins and the detector score.
                nlohmann::json keypoint_names = nlohmann::json::array();
                for (const char* name : sam3d::kMhr70KeypointNames)
                    keypoint_names.push_back(name);
                output["keypoint_names"] = std::move(keypoint_names);

                nlohmann::json skeleton_pairs = nlohmann::json::array();
                for (const auto& pair : sam3d::kMhr70SkeletonPairs)
                    skeleton_pairs.push_back({pair[0], pair[1]});
                output["skeleton_pairs"] = std::move(skeleton_pairs);

                if (image.width > 0 && image.height > 0)
                {
                    sam3d::Mhr70ConfidenceInput confidence_input;
                    confidence_input.keypoints_3d = result.pred_keypoints_3d;
                    confidence_input.keypoints_2d = result.pred_keypoints_2d;
                    confidence_input.cam_t = result.pred_cam_t;
                    confidence_input.bboxes = bboxes;
                    confidence_input.det_scores = det_scores;
                    confidence_input.batch_size = result.batch_size;
                    confidence_input.image_width = image.width;
                    confidence_input.image_height = image.height;
                    output["keypoint_confidence"] = vec_to_2d(
                        sam3d::mhr70_keypoint_confidence(confidence_input),
                        result.batch_size,
                        70
                    );
                }

                output["pred_cam_t"] = vec_to_2d(result.pred_cam_t, result.batch_size, 3);
                output["focal_length"] = result.focal_length;
                output["global_rot"] = vec_to_2d(result.global_rot, result.batch_size, 3);
                output["scale_params"] = vec_to_2d(result.scale_params, result.batch_size, 28);
                output["pred_joint_coords"] = vec_to_3d(result.pred_joint_coords, result.batch_size, 127, 3);
                output["pred_global_rots"] = vec_to_4d(result.pred_global_rots, result.batch_size, 127, 3, 3);

                if (request.pose || !options_.pose_out_path.empty())
                {
                    const auto t_rt0 = Clock::now();

                    nlohmann::json people_json = nlohmann::json::array();
                    nlohmann::json first_pose_json;

                    const std::size_t rot_stride = sam3d::kMhrJointCount * 9;
                    const std::size_t joint_stride = sam3d::kMhrJointCount * 3;

                    for (std::size_t b = 0; b < result.batch_size; ++b)
                    {
                        const std::span<const float> rots(
                            result.pred_fused_global_rots.data() + b * rot_stride, rot_stride);
                        const std::span<const float> joints(
                            result.pred_joint_coords.data() + b * joint_stride, joint_stride);

                        retargeting::default_rig::VisibilityOptions visibility;
                        visibility.check_visibility = true;
                        visibility.mask_offscreen = request.mask_offscreen;
                        visibility.image_width = image.width;
                        visibility.image_height = image.height;
                        visibility.focal_length = result.focal_length[b];
                        visibility.pred_cam_t = {
                            result.pred_cam_t[b * 3 + 0],
                            result.pred_cam_t[b * 3 + 1],
                            result.pred_cam_t[b * 3 + 2]};

                        auto pose = retargeting::default_rig::retarget_mhr_to_default_rig(
                            rots, joints, runner_->manifest(), runner_->includes_hands(), visibility
                        );

                        if (result.batch_size > 1)
                        {
                            const float dx = result.pred_cam_t[b * 3 + 0] - result.pred_cam_t[0];
                            const float dy = result.pred_cam_t[b * 3 + 1] - result.pred_cam_t[1];
                            const float dz = result.pred_cam_t[b * 3 + 2] - result.pred_cam_t[2];
                            pose.root_translation[0] += dx;
                            pose.root_translation[1] -= dz;
                            pose.root_translation[2] -= dy;
                        }

                        auto pose_json = retargeting::default_rig::to_default_pose_json(pose);
                        pose_json["person_index"] = b;
                        pose_json["bbox_xyxy"] = {
                            bboxes[b * 4 + 0], bboxes[b * 4 + 1],
                            bboxes[b * 4 + 2], bboxes[b * 4 + 3]};
                        pose_json["detection_score"] = b < det_scores.size() ? det_scores[b] : 1.0f;

                        if (b == 0)
                            first_pose_json = pose_json;
                        people_json.push_back(std::move(pose_json));
                    }

                    nlohmann::json pose_doc;
                    if (!first_pose_json.is_null())
                        pose_doc = first_pose_json;
                    else
                        pose_doc["skeleton_type"] = "default";

                    pose_doc["batch_size"] = result.batch_size;
                    pose_doc["people"] = std::move(people_json);
                    pose_doc["model_revision"] = runner_->manifest().model_revision;
                    pose_doc["active_provider"] = inference::provider_name(runner_->active_provider());
                    pose_doc["include_hands"] = runner_->includes_hands();

                    if (!options_.pose_out_path.empty())
                        write_text_file(options_.pose_out_path, pose_doc.dump(2) + "\n");

                    outcome.pose = std::move(pose_doc);
                    outcome.timings.retarget_ms = elapsed_ms(t_rt0);
                }

                if (want_face)
                {
                    const auto faces =
                        face_pipeline_->process(image.pixels, image.height, image.width);
                    output["face"] = face_results_to_json(faces, options_.include_landmarks);
                }

                if (!options_.mhr_obj_path.empty() && result.batch_size > 0)
                {
                    sam3d::export_mhr_scene_obj(
                        options_.mhr_obj_path,
                        result.batch_size,
                        result.pred_vertices,
                        result.pred_joint_coords,
                        result.pred_cam_t,
                        runner_->mhr().joint_parents()
                    );
                }

                return outcome;
            }

            FaceOutcome face(const std::filesystem::path& image_path)
            {
                const auto t_img = Clock::now();
                const inference::RgbImage image = inference::load_image(image_path);
                FaceOutcome outcome;
                outcome.timings.image_load_ms = elapsed_ms(t_img);

                const bool already_loaded = face_pipeline_.has_value();
                const auto t_load = Clock::now();
                load_face();
                if (!already_loaded)
                    outcome.timings.pipeline_load_ms = elapsed_ms(t_load);

                const auto t_infer = Clock::now();
                const auto faces =
                    face_pipeline_->process(image.pixels, image.height, image.width);
                outcome.timings.infer_ms = elapsed_ms(t_infer);

                // Exactly the document `sam3d-cli --face --out` writes, so
                // the one-shot fallback and the worker are interchangeable.
                nlohmann::json& payload = outcome.document;
                payload["image"] = image_path.string();
                payload["width"] = image.width;
                payload["height"] = image.height;
                payload["provider"] = inference::provider_name(
                    face_pipeline_->active_provider()
                );
                payload["fell_back_to_cpu"] = face_pipeline_->fell_back_to_cpu();
                payload["faces"] = face_results_to_json(
                    faces, options_.include_landmarks
                );
                return outcome;
            }

        private:
            Options options_;
            bool body_loaded_ = false;
            InferTimings load_timings_{};
            std::optional<sam3d::BodyRunner> runner_;
            std::optional<inference::PersonDetector> detector_;
            std::optional<face::FacePipeline> face_pipeline_;
        };

        // Per-request timing document for the worker (load costs are
        // reported once in the ready line instead).
        nlohmann::json timings_to_json(const InferTimings& timings)
        {
            return nlohmann::json{
                {"image_load", timings.image_load_ms},
                {"det_infer", timings.det_infer_ms},
                {"retarget", timings.retarget_ms},
                {"crop", timings.frame.crop_ms},
                {"backbone", timings.frame.backbone_ms},
                {"dec_onnx", timings.frame.decoder_onnx_ms},
                {"mhr_fwd", timings.frame.mhr_forward_ms},
                {"hand_box", timings.frame.hand_box_ms},
                {"hand_branch", timings.frame.hand_branch_ms},
                {"body_refine", timings.frame.body_refine_ms},
                {"final_mhr", timings.frame.final_mhr_ms},
                {"total", timings.frame.total_ms}
            };
        }

        nlohmann::json error_response(
            const nlohmann::json& id,
            const char* type,
            const std::string& message
        )
        {
            nlohmann::json response;
            response["id"] = id;
            response["ok"] = false;
            response["error"] = {{"type", type}, {"message", message}};
            return response;
        }

        // Duplicates the current stdout as the JSON protocol stream and
        // points fd 1 at stderr, so anything the process (or a library)
        // writes to stdout lands in the log instead of corrupting the
        // JSON-lines protocol.  Returns nullptr on failure.
        std::FILE* open_json_stream()
        {
#ifdef _WIN32
            const int fd = _dup(_fileno(stdout));
            if (fd < 0)
                return nullptr;
            _setmode(fd, _O_BINARY);

            std::FILE* stream = _fdopen(fd, "wb");
            if (!stream)
            {
                _close(fd);
                return nullptr;
            }

            _dup2(_fileno(stderr), _fileno(stdout));
            return stream;
#else
            const int fd = dup(STDOUT_FILENO);
            if (fd < 0)
                return nullptr;

            std::FILE* stream = fdopen(fd, "w");
            if (!stream)
            {
                close(fd);
                return nullptr;
            }

            dup2(STDERR_FILENO, STDOUT_FILENO);
            return stream;
#endif
        }

        enum class LineStatus
        {
            Ok,
            TooLong,
            Eof
        };

        // Reads one newline-terminated line, never buffering more than
        // kMaxRequestLineBytes.  An oversized line is drained and reported as
        // TooLong instead of being read into memory.
        LineStatus read_request_line(std::istream& input, std::string& line)
        {
            line.clear();

            int ch = input.get();
            if (ch == std::char_traits<char>::eof())
                return LineStatus::Eof;

            while (ch != std::char_traits<char>::eof() && ch != '\n')
            {
                if (line.size() >= kMaxRequestLineBytes)
                {
                    while ((ch = input.get()) != std::char_traits<char>::eof() && ch != '\n')
                    {
                    }
                    return LineStatus::TooLong;
                }

                line.push_back(static_cast<char>(ch));
                ch = input.get();
            }

            return LineStatus::Ok;
        }

        // Reads the optional "target" string of a worker request and checks it
        // against the accepted set, so a typo cannot silently do nothing.
        std::string read_request_target(
            const nlohmann::json& request,
            const std::string& fallback,
            const std::vector<std::string>& allowed
        )
        {
            std::string target = fallback;
            if (request.contains("target"))
            {
                if (!request["target"].is_string())
                    throw std::runtime_error("\"target\" must be a string");
                target = request["target"].get<std::string>();
            }

            for (const std::string& candidate : allowed)
            {
                if (target == candidate)
                    return target;
            }

            throw std::runtime_error("unknown target: " + target);
        }
    }

    int run_providers()
    {
        std::cout << "sam3d-cli | ONNX Runtime " << Ort::GetVersionString() << "\n";
        for (const auto& provider : Ort::GetAvailableProviders())
            std::cout << "  - " << provider << "\n";
        return 0;
    }

    int run_verify(const Options& options)
    {
        const auto scope = options.full_bundle ? sam3d::BundleScope::Full : sam3d::BundleScope::BodyOnly;
        const auto manifest = sam3d::load_model_manifest(options.manifest_path);
        sam3d::verify_model_bundle(options.bundle_root, manifest, scope);

        std::cout << "Bundle verification OK ("
                  << (scope == sam3d::BundleScope::Full ? "full" : "body-only")
                  << ", revision " << manifest.model_revision << ")\n";
        return 0;
    }

    int run_face(const Options& options)
    {
        const std::filesystem::path image_path = validated_image_path(
            options.image_path.string()
        );

        const auto t0 = Clock::now();
        const inference::RgbImage image = inference::load_image(image_path);
        const double image_load_ms = elapsed_ms(t0);

        face::FacePipelineConfig config;
        config.preferred_provider = options.provider;
        config.allow_cpu_fallback = !options.strict_provider;
        config.min_detection_confidence = options.face_min_confidence;
        if (options.verify_integrity)
            apply_face_manifest_expectations(config, options.face_models);

        const auto t1 = Clock::now();
        const face::FacePipeline pipeline = face::FacePipeline::load(options.face_models, config);
        const double pipeline_load_ms = elapsed_ms(t1);

        const auto t2 = Clock::now();
        const auto results = pipeline.process(image.pixels, image.height, image.width);
        const double infer_ms = elapsed_ms(t2);

        nlohmann::json payload;
        payload["image"] = image_path.string();
        payload["width"] = image.width;
        payload["height"] = image.height;
        payload["provider"] = inference::provider_name(pipeline.active_provider());
        payload["fell_back_to_cpu"] = pipeline.fell_back_to_cpu();
        payload["faces"] = face_results_to_json(results, options.include_landmarks);

        const std::string text = payload.dump(2) + "\n";
        if (options.out_path.empty())
            std::cout << text;
        else
            write_text_file(options.out_path, text);

        if (options.profile)
        {
            std::cerr << std::fixed << std::setprecision(2)
                      << "[Profile] provider=" << inference::provider_name(pipeline.active_provider())
                      << " image_load=" << image_load_ms << "ms"
                      << " pipeline_load=" << pipeline_load_ms << "ms"
                      << " infer=" << infer_ms << "ms\n";
        }

        return results.empty() ? 2 : 0;
    }

    int run_infer(const Options& options)
    {
        if (!std::filesystem::exists(options.bundle_root))
        {
            std::cerr << "sam3d-cli: model bundle not found: " << options.bundle_root
                      << " (run `pixi run download-body` to fetch it)\n";
            return 77;
        }

        InferRequest request;
        request.image_path = validated_image_path(options.image_path.string());
        request.bboxes = options.bboxes;
        request.face = options.run_face;
        request.mask_offscreen = options.mask_offscreen;

        InferEngine engine(options);
        const InferOutcome outcome = engine.infer(request);

        if (!options.out_path.empty())
            write_text_file(options.out_path, outcome.output.dump(2) + "\n");
        else if (options.pose_out_path.empty() && options.mhr_obj_path.empty())
            std::cout << outcome.output.dump(2) + "\n";

        if (options.profile)
        {
            const InferTimings& timings = outcome.timings;
            const double net_frame_ms =
                timings.det_infer_ms + timings.frame.total_ms + timings.retarget_ms;

            std::cerr << std::fixed << std::setprecision(2)
                      << "[Profile] provider=" << inference::provider_name(engine.active_provider())
                      << " batch=" << outcome.batch_size
                      << " hands=" << (engine.includes_hands() ? "true" : "false") << "\n"
                      << "  startup : image_load=" << timings.image_load_ms << "ms"
                      << " det_load=" << timings.det_load_ms << "ms"
                      << " runner_load=" << timings.runner_load_ms << "ms\n"
                      << "  frame   : det_infer=" << timings.det_infer_ms << "ms"
                      << " crop=" << timings.frame.crop_ms << "ms"
                      << " backbone=" << timings.frame.backbone_ms << "ms"
                      << " dec_onnx=" << timings.frame.decoder_onnx_ms << "ms"
                      << " mhr_fwd=" << timings.frame.mhr_forward_ms << "ms\n"
                      << "            hand_box=" << timings.frame.hand_box_ms << "ms"
                      << " hand_branch=" << timings.frame.hand_branch_ms << "ms"
                      << " body_refine=" << timings.frame.body_refine_ms << "ms"
                      << " final_mhr=" << timings.frame.final_mhr_ms << "ms"
                      << " retarget=" << timings.retarget_ms << "ms\n"
                      << "  net_frame_total=" << net_frame_ms << "ms ("
                      << (net_frame_ms > 0.0 ? (1000.0 / net_frame_ms) : 0.0) << " FPS)\n";
        }

        return 0;
    }

    // Persistent JSON-lines worker: serves one request per line on stdin
    // with one response per line on stdout ({"op": "ping" | "preload" |
    // "infer" | "face" | "shutdown"}).  ``preload`` loads the body model (the
    // Engine panel's Load button); ``face`` keeps the face landmarker sessions
    // resident across calls and never loads or runs the ViT-H body model.
    // Models are loaded on first use, so a face-only worker starts without
    // touching the body bundle.  Every request is answered individually: a
    // malformed or failing request produces an error response and leaves the
    // worker alive.
    int run_worker(const Options& options)
    {
        // The JSON protocol gets a dedicated stream duplicated from the
        // original stdout; fd 1 itself is redirected to stderr so stray
        // library writes cannot corrupt the protocol.
        std::FILE* json_out = open_json_stream();
        if (!json_out)
        {
            std::cerr << "sam3d-cli: cannot open the worker JSON stream\n";
            return 1;
        }
        const auto t_start = Clock::now();

        const auto emit = [json_out](const nlohmann::json& document)
        {
            const std::string line = document.dump(
                -1, ' ', false, nlohmann::json::error_handler_t::replace
            );
            std::fputs(line.c_str(), json_out);
            std::fputc('\n', json_out);
            std::fflush(json_out);
        };

        InferEngine engine(options);

        // Nothing loads eagerly: the face sessions arrive with the first
        // `face` request and the body runner with the first `infer`, so the
        // worker is ready immediately and a face-only session never pays for
        // the ViT-H model.  Startup failures are reported per request.
        nlohmann::json ready;
        ready["ok"] = true;
        ready["op"] = "ready";
        ready["provider"] = inference::provider_name(options.provider);
        ready["cold_load_ms"] = std::max(elapsed_ms(t_start), 0.001);
        ready["body_loaded"] = engine.body_loaded();
        ready["face_loaded"] = engine.face_loaded();
        emit(ready);

        std::string line;
        for (;;)
        {
            const LineStatus line_status = read_request_line(std::cin, line);
            if (line_status == LineStatus::Eof)
                break;
            if (line_status == LineStatus::TooLong)
            {
                emit(error_response(
                    nullptr,
                    "RequestTooLarge",
                    "request line exceeds the " +
                        std::to_string(kMaxRequestLineBytes) + " byte limit"
                ));
                continue;
            }

            if (line.find_first_not_of(" \t\r") == std::string::npos)
                continue;

            nlohmann::json id = nullptr;
            try
            {
                const nlohmann::json request = nlohmann::json::parse(line);
                if (!request.is_object())
                    throw std::runtime_error("request must be a JSON object");

                if (request.contains("id"))
                    id = request["id"];

                std::string op;
                if (request.contains("op"))
                {
                    if (!request["op"].is_string())
                        throw std::runtime_error("\"op\" must be a string");
                    op = request["op"].get<std::string>();
                }

                if (op == "ping")
                {
                    emit({
                        {"id", id},
                        {"ok", true},
                        {"op", "pong"},
                        {"body_loaded", engine.body_loaded()},
                        {"face_loaded", engine.face_loaded()},
                    });
                    continue;
                }

                if (op == "shutdown")
                {
                    emit({{"id", id}, {"ok", true}, {"op", "bye"}});
                    break;
                }

                if (op == "preload")
                {
                    // An older client sends no target; keep its behaviour by
                    // loading the body (and the face sessions when the worker
                    // was started with --face).
                    const std::string target = read_request_target(
                        request,
                        options.run_face ? "both" : "body",
                        {"body", "face", "both"}
                    );

                    const auto t_load = Clock::now();
                    if (target == "body" || target == "both")
                        engine.load_body();
                    if (target == "face" || target == "both")
                        engine.load_face();

                    emit({
                        {"id", id},
                        {"ok", true},
                        {"op", "preloaded"},
                        {"target", target},
                        {"provider", inference::provider_name(engine.active_provider())},
                        {"cold_load_ms", std::max(elapsed_ms(t_load), 0.001)},
                        {"body_loaded", engine.body_loaded()},
                        {"face_loaded", engine.face_loaded()},
                    });
                    continue;
                }

                if (op == "unload")
                {
                    const std::string target = read_request_target(
                        request, "all", {"body", "face", "all"}
                    );
                    if (target == "body" || target == "all")
                        engine.unload_body();
                    if (target == "face" || target == "all")
                        engine.unload_face();

                    emit({
                        {"id", id},
                        {"ok", true},
                        {"op", "unloaded"},
                        {"target", target},
                        {"body_loaded", engine.body_loaded()},
                        {"face_loaded", engine.face_loaded()},
                    });
                    continue;
                }

                if (op == "face")
                {
                    if (!request.contains("image_path") ||
                        !request["image_path"].is_string())
                    {
                        throw std::runtime_error(
                            "face request requires \"image_path\""
                        );
                    }

                    const FaceOutcome outcome = engine.face(
                        validated_image_path(request["image_path"].get<std::string>())
                    );

                    nlohmann::json response;
                    response["id"] = id;
                    response["ok"] = true;
                    response["body_loaded"] = engine.body_loaded();
                    response["face_loaded"] = engine.face_loaded();
                    response["result"] = outcome.document;
                    response["timing_ms"] = {
                        {"image_load", outcome.timings.image_load_ms},
                        {"pipeline_load", outcome.timings.pipeline_load_ms},
                        {"infer", outcome.timings.infer_ms},
                        {"total",
                         outcome.timings.image_load_ms +
                             outcome.timings.pipeline_load_ms +
                             outcome.timings.infer_ms}
                    };
                    emit(response);
                    continue;
                }

                if (op != "infer")
                {
                    throw std::runtime_error(
                        "unknown op: " + (op.empty() ? std::string("<missing>") : op)
                    );
                }

                InferRequest infer_request;
                if (request.contains("image_path") && request["image_path"].is_string())
                    infer_request.image_path =
                        validated_image_path(request["image_path"].get<std::string>());

                if (infer_request.image_path.empty() &&
                    request.contains("image_b64") && request["image_b64"].is_string())
                {
                    infer_request.image_b64 = request["image_b64"].get<std::string>();
                }

                if (infer_request.image_path.empty() && infer_request.image_b64.empty())
                {
                    throw std::runtime_error(
                        "infer request requires \"image_path\" or \"image_b64\""
                    );
                }

                if (request.contains("options"))
                {
                    const nlohmann::json& request_options = request["options"];
                    if (!request_options.is_object())
                        throw std::runtime_error("\"options\" must be a JSON object");

                    if (request_options.contains("bbox"))
                    {
                        const nlohmann::json& bbox = request_options["bbox"];
                        if (!bbox.is_array() || bbox.empty() || bbox.size() % 4 != 0)
                        {
                            throw std::runtime_error(
                                "\"options.bbox\" must be an array of x1 y1 x2 y2 values"
                            );
                        }
                        for (const nlohmann::json& component : bbox)
                            infer_request.bboxes.push_back(component.get<float>());
                    }
                    if (request_options.contains("mask_offscreen"))
                        infer_request.mask_offscreen =
                            request_options["mask_offscreen"].get<bool>();
                    if (request_options.contains("face"))
                        infer_request.face = request_options["face"].get<bool>();
                    if (request_options.contains("pose"))
                        infer_request.pose = request_options["pose"].get<bool>();
                }

                const InferOutcome outcome = engine.infer(infer_request);

                nlohmann::json response;
                response["id"] = id;
                response["ok"] = true;
                response["body_loaded"] = engine.body_loaded();
                response["face_loaded"] = engine.face_loaded();
                response["result"] = outcome.output;
                response["pose"] = outcome.pose;
                response["timing_ms"] = timings_to_json(outcome.timings);
                emit(response);
            }
            catch (const nlohmann::json::parse_error& error)
            {
                emit(error_response(id, "ParseError", error.what()));
            }
            catch (const std::runtime_error& error)
            {
                emit(error_response(id, "RuntimeError", error.what()));
            }
            catch (const std::exception& error)
            {
                emit(error_response(id, "Exception", error.what()));
            }
            catch (...)
            {
                emit(error_response(id, "Unknown", "unknown error"));
            }
        }

        std::fclose(json_out);
        return 0;
    }
}
