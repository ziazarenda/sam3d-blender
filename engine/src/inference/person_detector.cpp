#include "inference/person_detector.hpp"
#include "sam3d/file_integrity.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace inference
{
    namespace
    {
        // The detector manifest names its model with a relative path; the
        // path must not escape the manifest folder through an absolute path
        // or a `..` component.
        std::filesystem::path checked_relative_path(const std::string& value)
        {
            const std::filesystem::path path(value);

            if (path.empty() || path.is_absolute())
                throw std::runtime_error("Detector manifest path must be relative");

            for (const auto& part : path)
            {
                if (part == "..")
                    throw std::runtime_error("Detector manifest path cannot contain ..");
            }

            return path;
        }

        float compute_iou(const PersonDetection& a, const PersonDetection& b) noexcept
        {
            const float xx1 = std::max(a.x1, b.x1);
            const float yy1 = std::max(a.y1, b.y1);
            const float xx2 = std::min(a.x2, b.x2);
            const float yy2 = std::min(a.y2, b.y2);

            const float iw = std::max(0.0f, xx2 - xx1);
            const float ih = std::max(0.0f, yy2 - yy1);
            const float inter = iw * ih;
            if (inter <= 0.0f)
                return 0.0f;

            const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
            const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
            const float denom = area_a + area_b - inter;
            return denom > 0.0f ? (inter / denom) : 0.0f;
        }

        // Resizes and fills `nchw_out` ([3, 640, 640] BGR float) and returns
        // the letterbox scale factor. The buffer is caller-owned scratch so
        // the 4.9 MB input is allocated once and reused across detect() calls.
        float preprocess_yolox(
            std::span<const std::uint8_t> image_rgb,
            std::size_t height,
            std::size_t width,
            std::vector<float>& nchw_out
        )
        {
            if (height == 0 || width == 0)
                throw std::runtime_error("Image dimensions must be positive");
            if (width > std::numeric_limits<std::size_t>::max() / height / 3 ||
                image_rgb.size() != height * width * 3)
                throw std::runtime_error("image_rgb size does not match H * W * 3");

            constexpr std::size_t S = kYoloxInputSize;
            const float scale = std::min(
                static_cast<float>(S) / static_cast<float>(height),
                static_cast<float>(S) / static_cast<float>(width)
            );

            const std::size_t resized_w = std::clamp<std::size_t>(
                static_cast<std::size_t>(static_cast<float>(width) * scale), 1, S
            );
            const std::size_t resized_h = std::clamp<std::size_t>(
                static_cast<std::size_t>(static_cast<float>(height) * scale), 1, S
            );

            constexpr std::size_t plane = S * S;
            nchw_out.assign(3 * plane, 114.0f);
            std::vector<float>& nchw = nchw_out;

            const float inv_scale = 1.0f / scale;

            for (std::size_t dy = 0; dy < resized_h; ++dy)
            {
                const float sy = std::min(
                    (static_cast<float>(dy) + 0.5f) * inv_scale - 0.5f,
                    static_cast<float>(height - 1)
                );
                const float fy = std::max(0.0f, sy);
                const std::size_t y0 = static_cast<std::size_t>(fy);
                const std::size_t y1 = std::min(y0 + 1, height - 1);
                const float wy1 = fy - static_cast<float>(y0);
                const float wy0 = 1.0f - wy1;

                for (std::size_t dx = 0; dx < resized_w; ++dx)
                {
                    const float sx = std::min(
                        (static_cast<float>(dx) + 0.5f) * inv_scale - 0.5f,
                        static_cast<float>(width - 1)
                    );
                    const float fx = std::max(0.0f, sx);
                    const std::size_t x0 = static_cast<std::size_t>(fx);
                    const std::size_t x1 = std::min(x0 + 1, width - 1);
                    const float wx1 = fx - static_cast<float>(x0);
                    const float wx0 = 1.0f - wx1;

                    const std::size_t dst_off = dy * S + dx;
                    const std::size_t idx00 = (y0 * width + x0) * 3;
                    const std::size_t idx10 = (y0 * width + x1) * 3;
                    const std::size_t idx01 = (y1 * width + x0) * 3;
                    const std::size_t idx11 = (y1 * width + x1) * 3;

                    // RGB -> BGR, 0..255 float
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        const std::size_t rgb_c = 2 - c;
                        const float v00 = static_cast<float>(image_rgb[idx00 + rgb_c]);
                        const float v10 = static_cast<float>(image_rgb[idx10 + rgb_c]);
                        const float v01 = static_cast<float>(image_rgb[idx01 + rgb_c]);
                        const float v11 = static_cast<float>(image_rgb[idx11 + rgb_c]);
                        nchw[c * plane + dst_off] =
                            wy0 * (wx0 * v00 + wx1 * v10) +
                            wy1 * (wx0 * v01 + wx1 * v11);
                    }
                }
            }

            return scale;
        }
    }

    std::vector<PersonDetection> decode_yolox_person_boxes(
        std::span<const float> raw_output,
        float scale,
        std::size_t image_width,
        std::size_t image_height,
        float score_threshold,
        float nms_threshold,
        std::size_t max_detections,
        int person_class_id
    )
    {
        if (raw_output.size() != kYoloxAnchorCount * kYoloxStrideWidth)
            throw std::runtime_error("YOLOX output must contain 8400 * 85 floats");
        if (scale <= 0.0f)
            throw std::runtime_error("YOLOX scale must be positive");
        if (person_class_id < 0 || person_class_id >= 80)
            throw std::runtime_error("person_class_id must be in [0, 79]");

        constexpr std::array<int, 3> kStrides{8, 16, 32};
        std::vector<PersonDetection> candidates;

        const float img_w = static_cast<float>(image_width);
        const float img_h = static_cast<float>(image_height);

        std::size_t anchor = 0;
        for (const int stride : kStrides)
        {
            const std::size_t grid_size = kYoloxInputSize / static_cast<std::size_t>(stride);
            const float f_stride = static_cast<float>(stride);

            for (std::size_t gy = 0; gy < grid_size; ++gy)
            {
                for (std::size_t gx = 0; gx < grid_size; ++gx, ++anchor)
                {
                    const float* row = raw_output.data() + anchor * kYoloxStrideWidth;
                    const float obj = row[4];
                    if (obj < score_threshold)
                        continue;

                    const float cls = row[5 + static_cast<std::size_t>(person_class_id)];
                    const float score = obj * cls;
                    if (score < score_threshold)
                        continue;

                    const float cx = (row[0] + static_cast<float>(gx)) * f_stride;
                    const float cy = (row[1] + static_cast<float>(gy)) * f_stride;
                    const float bw = std::exp(row[2]) * f_stride;
                    const float bh = std::exp(row[3]) * f_stride;

                    const float x1 = std::clamp((cx - bw * 0.5f) / scale, 0.0f, img_w);
                    const float y1 = std::clamp((cy - bh * 0.5f) / scale, 0.0f, img_h);
                    const float x2 = std::clamp((cx + bw * 0.5f) / scale, 0.0f, img_w);
                    const float y2 = std::clamp((cy + bh * 0.5f) / scale, 0.0f, img_h);

                    if (x2 > x1 + 1.0f && y2 > y1 + 1.0f)
                        candidates.push_back({x1, y1, x2, y2, score});
                }
            }
        }

        std::sort(
            candidates.begin(),
            candidates.end(),
            [](const PersonDetection& a, const PersonDetection& b)
            {
                return a.score > b.score;
            }
        );

        std::vector<PersonDetection> kept;
        kept.reserve(std::min(candidates.size(), max_detections));

        for (const auto& cand : candidates)
        {
            bool suppressed = false;
            for (const auto& k : kept)
            {
                if (compute_iou(cand, k) > nms_threshold)
                {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed)
            {
                kept.push_back(cand);
                if (kept.size() >= max_detections)
                    break;
            }
        }

        return kept;
    }

    PersonDetector::PersonDetector(
        DetectorConfig config,
        BackendSelection selection,
        Ort::Session session,
        std::string input_name,
        std::string output_name
    )
        : config_(std::move(config))
        , backend_(std::move(selection.backend))
        , active_provider_(selection.active)
        , fell_back_to_cpu_(selection.fell_back_to_cpu)
        , fallback_reason_(std::move(selection.fallback_reason))
        , session_(std::move(session))
        , input_name_(std::move(input_name))
        , output_name_(std::move(output_name))
    {
    }

    PersonDetector PersonDetector::load(
        const std::filesystem::path& model_path,
        const DetectorConfig& config
    )
    {
        if (!config.expected_sha256.empty() && config.expected_bytes > 0)
            sam3d::verify_file(model_path, config.expected_bytes, config.expected_sha256);

        auto selection = create_backend_with_fallback(
            config.preferred_provider, config.allow_cpu_fallback
        );

        auto session = create_session_with_fallback(
            model_path, config.backend_config, config.allow_cpu_fallback, selection
        );

        std::string in_name = session_input_name(session);
        std::string out_name = session_output_name(session);

        return PersonDetector(
            config,
            std::move(selection),
            std::move(session),
            std::move(in_name),
            std::move(out_name)
        );
    }

    PersonDetector PersonDetector::load_from_manifest(
        const std::filesystem::path& manifest_path,
        DetectorConfig config
    )
    {
        std::ifstream f(manifest_path);
        if (!f)
            throw std::runtime_error("Cannot open detector manifest: " + manifest_path.string());

        nlohmann::json root;
        f >> root;

        const std::filesystem::path rel = checked_relative_path(
            root.at("path").get<std::string>()
        );
        config.expected_bytes = root.at("bytes").get<std::uint64_t>();
        config.expected_sha256 = root.at("sha256").get<std::string>();
        if (root.contains("person_class_id"))
            config.person_class_id = root.at("person_class_id").get<int>();

        return load(manifest_path.parent_path() / rel, config);
    }

    std::vector<PersonDetection> PersonDetector::detect(
        std::span<const std::uint8_t> image_rgb,
        std::size_t height,
        std::size_t width
    )
    {
        const float scale = preprocess_yolox(image_rgb, height, width, yolox_input_);

        const std::array<int64_t, 4> in_shape{
            1, 3, static_cast<int64_t>(kYoloxInputSize), static_cast<int64_t>(kYoloxInputSize)
        };
        const char* out_names[] = {output_name_.c_str()};

        auto outputs = run_single_input(
            session_, input_name_.c_str(), yolox_input_, in_shape, out_names
        );

        const auto info = outputs[0].GetTensorTypeAndShapeInfo();
        const std::size_t count = info.GetElementCount();
        const float* ptr = outputs[0].GetTensorData<float>();

        return decode_yolox_person_boxes(
            std::span<const float>(ptr, count),
            scale,
            width,
            height,
            config_.score_threshold,
            config_.nms_threshold,
            config_.max_detections,
            config_.person_class_id
        );
    }
}
