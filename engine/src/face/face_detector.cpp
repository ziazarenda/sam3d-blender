#include "face/face_detector.hpp"

#include "sam3d/file_integrity.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace face
{
    namespace
    {
        constexpr std::array<int, 4> kBlazeFaceStrides{8, 16, 16, 16};

        float sigmoid(float value) noexcept
        {
            if (value >= 0.0f)
            {
                const float z = std::exp(-value);
                return 1.0f / (1.0f + z);
            }
            const float z = std::exp(value);
            return z / (1.0f + z);
        }

        float compute_iou(
            float ax,
            float ay,
            float aw,
            float ah,
            float bx,
            float by,
            float bw,
            float bh
        ) noexcept
        {
            const float x1 = std::max(ax, bx);
            const float y1 = std::max(ay, by);
            const float x2 = std::min(ax + aw, bx + bw);
            const float y2 = std::min(ay + ah, by + bh);

            const float iw = std::max(0.0f, x2 - x1);
            const float ih = std::max(0.0f, y2 - y1);
            const float inter = iw * ih;
            if (inter <= 0.0f)
                return 0.0f;

            const float area_a = std::max(0.0f, aw) * std::max(0.0f, ah);
            const float area_b = std::max(0.0f, bw) * std::max(0.0f, bh);
            const float denom = area_a + area_b - inter;
            return denom > 0.0f ? (inter / denom) : 0.0f;
        }

        // MediaPipe's weighted non-maximum suppression (Intersection over Union,
        // threshold 0.3 by default). Cluster members are merged into a single
        // score-weighted detection.
        std::vector<FaceDetection> weighted_nms(
            std::vector<FaceDetection> detections,
            float iou_threshold,
            std::size_t max_detections
        )
        {
            std::vector<FaceDetection> result;
            std::vector<bool> consumed(detections.size(), false);

            for (std::size_t seed = 0; seed < detections.size(); ++seed)
            {
                if (consumed[seed])
                    continue;

                const FaceDetection& best = detections[seed];

                std::vector<std::size_t> cluster{seed};
                consumed[seed] = true;

                for (std::size_t i = seed + 1; i < detections.size(); ++i)
                {
                    if (consumed[i])
                        continue;

                    const float iou = compute_iou(
                        best.x, best.y, best.width, best.height,
                        detections[i].x, detections[i].y, detections[i].width, detections[i].height
                    );
                    if (iou > iou_threshold)
                    {
                        cluster.push_back(i);
                        consumed[i] = true;
                    }
                }

                float total_score = 0.0f;
                for (const std::size_t index : cluster)
                    total_score += detections[index].score;

                FaceDetection merged = best;
                if (total_score > 0.0f)
                {
                    float x = 0.0f;
                    float y = 0.0f;
                    float w = 0.0f;
                    float h = 0.0f;
                    std::array<float, kDetectorKeypointCount> kx{};
                    std::array<float, kDetectorKeypointCount> ky{};

                    for (const std::size_t index : cluster)
                    {
                        const FaceDetection& det = detections[index];
                        const float weight = det.score / total_score;
                        x += weight * det.x;
                        y += weight * det.y;
                        w += weight * det.width;
                        h += weight * det.height;
                        for (std::size_t k = 0; k < kDetectorKeypointCount; ++k)
                        {
                            kx[k] += weight * det.keypoint_x[k];
                            ky[k] += weight * det.keypoint_y[k];
                        }
                    }

                    merged.x = x;
                    merged.y = y;
                    merged.width = w;
                    merged.height = h;
                    merged.keypoint_x = kx;
                    merged.keypoint_y = ky;
                }

                result.push_back(merged);
                if (result.size() >= max_detections)
                    break;
            }

            return result;
        }
    }

    std::vector<SsdAnchor> generate_ssd_anchors(
        std::size_t input_size,
        std::span<const int> strides,
        float min_scale,
        float max_scale,
        float anchor_offset,
        float interpolated_scale_aspect_ratio
    )
    {
        const auto scale_for = [min_scale, max_scale](std::size_t i, std::size_t n) noexcept
        {
            if (n == 1)
                return (min_scale + max_scale) * 0.5f;
            const float t = static_cast<float>(i) / static_cast<float>(n - 1);
            return min_scale + (max_scale - min_scale) * t;
        };

        std::vector<SsdAnchor> anchors;
        const std::size_t n = strides.size();

        std::size_t layer = 0;
        while (layer < n)
        {
            std::vector<float> scales;
            std::size_t last = layer;

            while (last < n && strides[last] == strides[layer])
            {
                scales.push_back(scale_for(last, n));
                if (interpolated_scale_aspect_ratio > 0.0f)
                {
                    const float next = last + 1 == n
                        ? 1.0f
                        : scale_for(last + 1, n);
                    scales.push_back(std::sqrt(scales.back() * next));
                }
                ++last;
            }

            const int stride = strides[layer];
            const std::size_t feature_map = static_cast<std::size_t>(
                std::ceil(static_cast<float>(input_size) / static_cast<float>(stride))
            );

            for (std::size_t y = 0; y < feature_map; ++y)
            {
                for (std::size_t x = 0; x < feature_map; ++x)
                {
                    for (std::size_t s = 0; s < scales.size(); ++s)
                    {
                        anchors.push_back(SsdAnchor{
                            (static_cast<float>(x) + anchor_offset) / static_cast<float>(feature_map),
                            (static_cast<float>(y) + anchor_offset) / static_cast<float>(feature_map)});
                    }
                }
            }

            layer = last;
        }

        return anchors;
    }

    std::vector<FaceDetection> decode_face_detections(
        std::span<const float> regressors,
        std::span<const float> classifiers,
        std::span<const SsdAnchor> anchors,
        float input_size,
        const LetterboxPadding& padding,
        float min_score,
        float nms_threshold
    )
    {
        if (regressors.size() != classifiers.size() * 16)
            throw std::runtime_error("BlazeFace regressor/classifier sizes are inconsistent");
        if (anchors.size() != classifiers.size())
            throw std::runtime_error("BlazeFace anchor count does not match classifier count");

        std::vector<FaceDetection> candidates;

        for (std::size_t i = 0; i < classifiers.size(); ++i)
        {
            const float score = sigmoid(classifiers[i]);
            if (score < min_score)
                continue;

            const float* raw = regressors.data() + i * 16;
            const SsdAnchor& anchor = anchors[i];

            // XYWH box format: raw[0..1] centre, raw[2..3] size, all in
            // pixels of the detector input.
            const float cx = raw[0] / input_size + anchor.x;
            const float cy = raw[1] / input_size + anchor.y;
            const float w = raw[2] / input_size;
            const float h = raw[3] / input_size;

            FaceDetection det;
            det.score = score;
            det.x = cx - w * 0.5f;
            det.y = cy - h * 0.5f;
            det.width = w;
            det.height = h;

            for (std::size_t k = 0; k < kDetectorKeypointCount; ++k)
            {
                det.keypoint_x[k] = raw[4 + 2 * k] / input_size + anchor.x;
                det.keypoint_y[k] = raw[5 + 2 * k] / input_size + anchor.y;
            }

            // Remove the letterbox: the detector works on a padded square, so
            // the coordinates have to be mapped back onto the source image.
            unletterbox_point(padding, det.x, det.y);
            det.width /= padding.width_scale;
            det.height /= padding.height_scale;
            for (std::size_t k = 0; k < kDetectorKeypointCount; ++k)
            {
                unletterbox_point(padding, det.keypoint_x[k], det.keypoint_y[k]);
            }

            candidates.push_back(det);
        }

        std::sort(
            candidates.begin(),
            candidates.end(),
            [](const FaceDetection& a, const FaceDetection& b)
            {
                return a.score > b.score;
            }
        );

        return weighted_nms(std::move(candidates), nms_threshold, 16);
    }

    FaceDetector::FaceDetector(
        FaceDetectorConfig config,
        inference::BackendSelection selection,
        Ort::Session session,
        std::string input_name,
        std::string regressors_name,
        std::string classifiers_name
    )
        : config_(std::move(config))
        , backend_(std::move(selection.backend))
        , active_provider_(selection.active)
        , fell_back_to_cpu_(selection.fell_back_to_cpu)
        , fallback_reason_(std::move(selection.fallback_reason))
        , session_(std::move(session))
        , input_name_(std::move(input_name))
        , regressors_name_(std::move(regressors_name))
        , classifiers_name_(std::move(classifiers_name))
        , anchors_(generate_ssd_anchors(kFaceDetectorInputSize, kBlazeFaceStrides))
    {
    }

    FaceDetector FaceDetector::load(
        const std::filesystem::path& model_path,
        const FaceDetectorConfig& config
    )
    {
        if (!config.expected_sha256.empty() && config.expected_bytes > 0)
            sam3d::verify_file(model_path, config.expected_bytes, config.expected_sha256);

        auto selection = inference::create_backend_with_fallback(
            config.preferred_provider, config.allow_cpu_fallback
        );

        Ort::Session session{nullptr};
        try
        {
            session = selection.backend->create_session(model_path, config.backend_config);
        }
        catch (const std::exception& error)
        {
            if (selection.active == inference::ExecutionProvider::CPU || !config.allow_cpu_fallback)
                throw;

            selection.backend = inference::create_backend(inference::ExecutionProvider::CPU);
            selection.active = inference::ExecutionProvider::CPU;
            selection.fell_back_to_cpu = true;
            selection.fallback_reason = error.what();
            session = selection.backend->create_session(model_path, config.backend_config);
        }

        Ort::AllocatorWithDefaultOptions alloc;
        std::string in_name = session.GetInputNameAllocated(0, alloc).get();
        std::string reg_name = session.GetOutputNameAllocated(0, alloc).get();
        std::string cls_name = session.GetOutputNameAllocated(1, alloc).get();

        return FaceDetector(
            config,
            std::move(selection),
            std::move(session),
            std::move(in_name),
            std::move(reg_name),
            std::move(cls_name)
        );
    }

    std::vector<FaceDetection> FaceDetector::detect(
        std::span<const std::uint8_t> image_rgb,
        std::size_t height,
        std::size_t width
    ) const
    {
        if (height == 0 || width == 0)
            throw std::runtime_error("Image dimensions must be positive");
        if (image_rgb.size() != height * width * 3)
            throw std::runtime_error("image_rgb size does not match H * W * 3");

        constexpr std::size_t S = kFaceDetectorInputSize;

        LetterboxPadding padding;
        const auto letterboxed = letterbox_square(image_rgb, height, width, S, padding);

        // The BlazeFace detector expects RGB normalized to [-1, 1].
        std::vector<float> input(S * S * 3);
        for (std::size_t i = 0; i < input.size(); ++i)
            input[i] = static_cast<float>(letterboxed[i]) / 127.5f - 1.0f;

        const std::array<int64_t, 4> in_shape{1, static_cast<int64_t>(S), static_cast<int64_t>(S), 3};
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto in_tensor = Ort::Value::CreateTensor<float>(
            mem, input.data(), input.size(), in_shape.data(), in_shape.size()
        );

        const char* in_names[] = {input_name_.c_str()};
        const char* out_names[] = {regressors_name_.c_str(), classifiers_name_.c_str()};

        auto outputs = session_.Run(
            Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 2
        );

        const auto reg_info = outputs[0].GetTensorTypeAndShapeInfo();
        const auto cls_info = outputs[1].GetTensorTypeAndShapeInfo();
        const float* reg = outputs[0].GetTensorData<float>();
        const float* cls = outputs[1].GetTensorData<float>();

        return decode_face_detections(
            std::span<const float>(reg, reg_info.GetElementCount()),
            std::span<const float>(cls, cls_info.GetElementCount()),
            anchors_,
            static_cast<float>(S),
            padding,
            config_.min_score,
            config_.nms_threshold
        );
    }
}
