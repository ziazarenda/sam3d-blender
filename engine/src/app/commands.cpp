#include "app/commands.hpp"

#include "face/face_constants.hpp"
#include "face/face_pipeline.hpp"
#include "inference/image_io.hpp"
#include "inference/person_detector.hpp"
#include "retargeting/makehuman/default_rig_retargeter.hpp"
#include "sam3d/body_runner.hpp"
#include "sam3d/file_integrity.hpp"
#include "sam3d/model_manifest.hpp"

#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace app
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        double elapsed_ms(Clock::time_point start)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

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
        const auto t0 = Clock::now();
        const inference::RgbImage image = inference::load_image(options.image_path);
        const double image_load_ms = elapsed_ms(t0);

        face::FacePipelineConfig config;
        config.preferred_provider = options.provider;
        config.allow_cpu_fallback = !options.strict_provider;
        config.min_detection_confidence = options.face_min_confidence;

        const auto t1 = Clock::now();
        const face::FacePipeline pipeline = face::FacePipeline::load(options.face_models, config);
        const double pipeline_load_ms = elapsed_ms(t1);

        const auto t2 = Clock::now();
        const auto results = pipeline.process(image.pixels, image.height, image.width);
        const double infer_ms = elapsed_ms(t2);

        nlohmann::json payload;
        payload["image"] = options.image_path.string();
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

        const auto t_img0 = Clock::now();
        const inference::RgbImage image = inference::load_image(options.image_path);
        const double image_load_ms = elapsed_ms(t_img0);

        double det_load_ms = 0.0;
        double det_infer_ms = 0.0;

        std::vector<float> bboxes = options.bboxes;
        std::vector<float> det_scores;

        if (bboxes.empty() && options.use_detector)
        {
            inference::DetectorConfig detector_config;
            detector_config.preferred_provider = options.provider;
            detector_config.allow_cpu_fallback = !options.strict_provider;
            detector_config.backend_config.device_id = options.device_id;
            detector_config.backend_config.intra_op_num_threads = options.threads;
            detector_config.score_threshold = options.detector_score;
            detector_config.nms_threshold = options.detector_nms;
            detector_config.max_detections = options.max_people;

            const auto t_dl0 = Clock::now();
            auto detector = inference::PersonDetector::load_from_manifest(
                options.detector_manifest, detector_config
            );
            det_load_ms = elapsed_ms(t_dl0);

            if (detector.fell_back_to_cpu())
                std::cerr << "Warning (detector): " << detector.fallback_reason()
                          << " -> falling back to CPU\n";

            const auto t_dr0 = Clock::now();
            const auto detections = detector.detect(image.pixels, image.height, image.width);
            det_infer_ms = elapsed_ms(t_dr0);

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

        sam3d::BodyRunnerConfig body_config;
        body_config.preferred_provider = options.provider;
        body_config.allow_cpu_fallback = !options.strict_provider;
        body_config.backend_config.device_id = options.device_id;
        body_config.backend_config.intra_op_num_threads = options.threads;
        body_config.verify_integrity = options.verify_integrity;
        body_config.include_hands = options.include_hands;

        const auto t_rl0 = Clock::now();
        auto runner = sam3d::BodyRunner::load(
            options.bundle_root, options.manifest_path, body_config
        );
        const double runner_load_ms = elapsed_ms(t_rl0);

        if (runner.fell_back_to_cpu())
        {
            std::cerr << "Warning: " << runner.fallback_reason()
                      << " -> falling back to CPU\n";
        }

        const auto result = runner.run(image.pixels, image.height, image.width, bboxes);

        nlohmann::json output;
        output["model_revision"] = runner.manifest().model_revision;
        output["active_provider"] = inference::provider_name(runner.active_provider());
        output["fell_back_to_cpu"] = runner.fell_back_to_cpu();
        output["fallback_reason"] = runner.fallback_reason();
        output["batch_size"] = result.batch_size;
        output["include_hands"] = runner.includes_hands();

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
        output["pred_cam_t"] = vec_to_2d(result.pred_cam_t, result.batch_size, 3);
        output["focal_length"] = result.focal_length;
        output["global_rot"] = vec_to_2d(result.global_rot, result.batch_size, 3);
        output["scale_params"] = vec_to_2d(result.scale_params, result.batch_size, 28);
        output["pred_joint_coords"] = vec_to_3d(result.pred_joint_coords, result.batch_size, 127, 3);
        output["pred_global_rots"] = vec_to_4d(result.pred_global_rots, result.batch_size, 127, 3, 3);

        double retarget_ms = 0.0;

        if (!options.makehuman_out_path.empty())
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

                retargeting::makehuman::VisibilityOptions visibility;
                visibility.check_visibility = true;
                visibility.mask_offscreen = options.mask_offscreen;
                visibility.image_width = image.width;
                visibility.image_height = image.height;
                visibility.focal_length = result.focal_length[b];
                visibility.pred_cam_t = {
                    result.pred_cam_t[b * 3 + 0],
                    result.pred_cam_t[b * 3 + 1],
                    result.pred_cam_t[b * 3 + 2]};

                auto pose = retargeting::makehuman::retarget_mhr_to_makehuman_default(
                    rots, joints, runner.manifest(), runner.includes_hands(), visibility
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

                auto pose_json = retargeting::makehuman::to_mpfb_pose_json(pose);
                pose_json["person_index"] = b;
                pose_json["bbox_xyxy"] = {
                    bboxes[b * 4 + 0], bboxes[b * 4 + 1],
                    bboxes[b * 4 + 2], bboxes[b * 4 + 3]};
                pose_json["detection_score"] = b < det_scores.size() ? det_scores[b] : 1.0f;

                if (b == 0)
                    first_pose_json = pose_json;
                people_json.push_back(std::move(pose_json));
            }

            nlohmann::json mh_json;
            if (!first_pose_json.is_null())
                mh_json = first_pose_json;
            else
                mh_json["skeleton_type"] = "default";

            mh_json["batch_size"] = result.batch_size;
            mh_json["people"] = std::move(people_json);
            mh_json["model_revision"] = runner.manifest().model_revision;
            mh_json["active_provider"] = inference::provider_name(runner.active_provider());
            mh_json["include_hands"] = runner.includes_hands();

            write_text_file(options.makehuman_out_path, mh_json.dump(2) + "\n");
            retarget_ms = elapsed_ms(t_rt0);
        }

        if (options.run_face)
        {
            face::FacePipelineConfig face_config;
            face_config.preferred_provider = options.provider;
            face_config.allow_cpu_fallback = !options.strict_provider;
            face_config.min_detection_confidence = options.face_min_confidence;

            const face::FacePipeline pipeline = face::FacePipeline::load(options.face_models, face_config);
            const auto faces = pipeline.process(image.pixels, image.height, image.width);
            output["face"] = face_results_to_json(faces, options.include_landmarks);
        }

        if (!options.mhr_obj_path.empty() && result.batch_size > 0)
        {
            sam3d::export_mhr_scene_obj(
                options.mhr_obj_path,
                result.batch_size,
                result.pred_vertices,
                result.pred_joint_coords,
                result.pred_cam_t,
                runner.mhr().joint_parents()
            );
        }

        if (!options.out_path.empty())
            write_text_file(options.out_path, output.dump(2) + "\n");
        else if (options.makehuman_out_path.empty() && options.mhr_obj_path.empty())
            std::cout << output.dump(2) + "\n";

        if (options.profile)
        {
            const auto& timings = result.timings;
            const double net_frame_ms = det_infer_ms + timings.total_ms + retarget_ms;
            std::cerr << std::fixed << std::setprecision(2)
                      << "[Profile] provider=" << inference::provider_name(runner.active_provider())
                      << " batch=" << result.batch_size
                      << " hands=" << (runner.includes_hands() ? "true" : "false") << "\n"
                      << "  startup : image_load=" << image_load_ms << "ms"
                      << " det_load=" << det_load_ms << "ms"
                      << " runner_load=" << runner_load_ms << "ms\n"
                      << "  frame   : det_infer=" << det_infer_ms << "ms"
                      << " crop=" << timings.crop_ms << "ms"
                      << " backbone=" << timings.backbone_ms << "ms"
                      << " dec_onnx=" << timings.decoder_onnx_ms << "ms"
                      << " mhr_fwd=" << timings.mhr_forward_ms << "ms\n"
                      << "            hand_box=" << timings.hand_box_ms << "ms"
                      << " hand_branch=" << timings.hand_branch_ms << "ms"
                      << " body_refine=" << timings.body_refine_ms << "ms"
                      << " final_mhr=" << timings.final_mhr_ms << "ms"
                      << " retarget=" << retarget_ms << "ms\n"
                      << "  net_frame_total=" << net_frame_ms << "ms ("
                      << (net_frame_ms > 0.0 ? (1000.0 / net_frame_ms) : 0.0) << " FPS)\n";
        }

        return 0;
    }
}
