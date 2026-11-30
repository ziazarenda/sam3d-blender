#include "face/face_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace face
{
    namespace
    {
        constexpr double kTwoPi = 6.283185307179586476925286766559;

        double normalize_radians(double angle) noexcept
        {
            return angle - kTwoPi * std::floor((angle + std::numbers::pi) / kTwoPi);
        }
    }

    FaceRoi make_face_roi(
        const FaceDetection& detection,
        std::size_t image_height,
        std::size_t image_width
    ) noexcept
    {
        const float w = static_cast<float>(image_width);
        const float h = static_cast<float>(image_height);

        FaceRoi roi;
        roi.center_x = (detection.x + detection.width * 0.5f) * w;
        roi.center_y = (detection.y + detection.height * 0.5f) * h;
        roi.width = detection.width * w * kFaceRoiScale;
        roi.height = detection.height * h * kFaceRoiScale;

        // The rotation aligns the RoI's x axis with the line joining the two
        // eye keypoints (MediaPipe DetectionsToRectsCalculator).
        const double dx = static_cast<double>(detection.keypoint_x[1] - detection.keypoint_x[0]) * w;
        const double dy = static_cast<double>(detection.keypoint_y[1] - detection.keypoint_y[0]) * h;
        roi.rotation = static_cast<float>(normalize_radians(-std::atan2(-dy, dx)));

        return roi;
    }

    std::vector<std::uint8_t> crop_face_roi(
        std::span<const std::uint8_t> image_rgb,
        std::size_t image_height,
        std::size_t image_width,
        const FaceRoi& roi,
        std::size_t out_size
    )
    {
        if (image_height == 0 || image_width == 0)
            throw std::runtime_error("Image dimensions must be positive");

        const float ca = std::cos(roi.rotation);
        const float sa = std::sin(roi.rotation);
        const float sx = roi.width / static_cast<float>(out_size);
        const float sy = roi.height / static_cast<float>(out_size);

        // dst -> src: src = centre + R(rotation) . (width * (u - 0.5),
        //                                                height * (v - 0.5))
        const float m00 = ca * sx;
        const float m01 = -sa * sy;
        const float m02 = roi.center_x - (ca * roi.width - sa * roi.height) * 0.5f;
        const float m10 = sa * sx;
        const float m11 = ca * sy;
        const float m12 = roi.center_y - (sa * roi.width + ca * roi.height) * 0.5f;

        return resample_affine(
            image_rgb,
            image_height,
            image_width,
            m00, m01, m02,
            m10, m11, m12,
            out_size
        );
    }

    void project_face_landmarks(
        const FaceLandmarkResult& crop_landmarks,
        const FaceRoi& roi,
        std::vector<float>& out_xyz
    )
    {
        const float ca = std::cos(roi.rotation);
        const float sa = std::sin(roi.rotation);

        if (crop_landmarks.xyz.size() < kFaceLandmarkCount * 3)
            throw std::runtime_error(
                "Face landmark result has fewer than 478 landmarks"
            );

        out_xyz.assign(crop_landmarks.xyz.size(), 0.0f);

        for (std::size_t i = 0; i < kFaceLandmarkCount; ++i)
        {
            const float u = crop_landmarks.xyz[i * 3 + 0] - 0.5f;
            const float v = crop_landmarks.xyz[i * 3 + 1] - 0.5f;

            out_xyz[i * 3 + 0] = roi.center_x + u * roi.width * ca - v * roi.height * sa;
            out_xyz[i * 3 + 1] = roi.center_y + u * roi.width * sa + v * roi.height * ca;
            out_xyz[i * 3 + 2] = crop_landmarks.xyz[i * 3 + 2] * roi.width;
        }
    }

    FacePipeline::FacePipeline(
        FacePipelineConfig config,
        FaceDetector detector,
        FaceLandmarkDetector landmarker,
        FaceBlendshapeModel blendshapes
    )
        : config_(std::move(config))
        , detector_(std::move(detector))
        , landmarker_(std::move(landmarker))
        , blendshapes_(std::move(blendshapes))
        , active_provider_(detector_.active_provider())
        , fell_back_to_cpu_(detector_.fell_back_to_cpu())
        , fallback_reason_(detector_.fallback_reason())
    {
    }

    FacePipeline FacePipeline::load(
        const std::filesystem::path& model_dir,
        const FacePipelineConfig& config
    )
    {
        FaceDetectorConfig detector_config;
        detector_config.preferred_provider = config.preferred_provider;
        detector_config.allow_cpu_fallback = config.allow_cpu_fallback;
        detector_config.backend_config = config.backend_config;
        detector_config.min_score = config.min_detection_confidence;
        detector_config.nms_threshold = config.nms_threshold;
        detector_config.expected_bytes = config.expected_detector_bytes;
        detector_config.expected_sha256 = config.expected_detector_sha256;

        FaceModelConfig landmark_config;
        landmark_config.preferred_provider = config.preferred_provider;
        landmark_config.allow_cpu_fallback = config.allow_cpu_fallback;
        landmark_config.backend_config = config.backend_config;
        landmark_config.expected_bytes = config.expected_landmark_bytes;
        landmark_config.expected_sha256 = config.expected_landmark_sha256;

        FaceModelConfig blendshape_config = landmark_config;
        blendshape_config.expected_bytes = config.expected_blendshape_bytes;
        blendshape_config.expected_sha256 = config.expected_blendshape_sha256;

        return FacePipeline(
            config,
            FaceDetector::load(model_dir / "face_detector.onnx", detector_config),
            FaceLandmarkDetector::load(model_dir / "face_landmarks_detector.onnx", landmark_config),
            FaceBlendshapeModel::load(model_dir / "face_blendshapes.onnx", blendshape_config)
        );
    }

    std::vector<FaceResult> FacePipeline::process(
        std::span<const std::uint8_t> image_rgb,
        std::size_t height,
        std::size_t width
    ) const
    {
        const auto detections = detector_.detect(image_rgb, height, width);

        std::vector<FaceResult> results;
        results.reserve(std::min(detections.size(), config_.max_faces));

        for (const FaceDetection& detection : detections)
        {
            if (results.size() >= config_.max_faces)
                break;

            const FaceRoi roi = make_face_roi(detection, height, width);
            const auto crop = crop_face_roi(
                image_rgb, height, width, roi, kFaceLandmarkInputSize
            );

            const FaceLandmarkResult crop_landmarks = landmarker_.detect(crop);

            FaceResult result;
            result.detection = detection;
            result.presence = crop_landmarks.presence;
            project_face_landmarks(crop_landmarks, roi, result.landmarks);
            result.blendshapes = blendshapes_.evaluate(result.landmarks);

            results.push_back(std::move(result));
        }

        return results;
    }
}
