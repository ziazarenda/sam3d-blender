#include "inference/crop_batch.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace inference
{
    std::uint16_t float_to_fp16(float value) noexcept
    {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
        const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
        const std::uint32_t exp = (bits >> 23) & 0xFFu;
        const std::uint32_t mant = bits & 0x7FFFFFu;

        if (exp == 0xFFu)
            return static_cast<std::uint16_t>(sign | 0x7C00u | (mant != 0 ? 0x0200u : 0u));

        const int new_exp = static_cast<int>(exp) - 127 + 15;
        if (new_exp >= 31)
            return static_cast<std::uint16_t>(sign | 0x7C00u);

        if (new_exp <= 0)
        {
            if (new_exp < -10)
                return sign;

            const std::uint32_t full_mant = mant | 0x800000u;
            const int shift = 14 - new_exp;
            std::uint32_t frac = full_mant >> shift;
            const std::uint32_t rem = full_mant & ((1u << shift) - 1u);
            const std::uint32_t half = 1u << (shift - 1);

            if (rem > half || (rem == half && (frac & 1u) != 0u))
                ++frac;

            return static_cast<std::uint16_t>(sign | frac);
        }

        std::uint32_t out_mant = mant >> 13;
        const std::uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (out_mant & 1u) != 0u))
        {
            ++out_mant;
            if ((out_mant & 0x0400u) != 0u)
            {
                out_mant = 0;
                if (new_exp + 1 >= 31)
                    return static_cast<std::uint16_t>(sign | 0x7C00u);
                return static_cast<std::uint16_t>(
                    sign | (static_cast<std::uint32_t>(new_exp + 1) << 10)
                );
            }
        }

        return static_cast<std::uint16_t>(
            sign | (static_cast<std::uint32_t>(new_exp) << 10) | out_mant
        );
    }

    namespace
    {
        // Degenerate boxes can push the bilinear sample coordinate far
        // outside the image (or to inf/NaN); casting those to int is
        // undefined behaviour. Clamping keeps the tap index in int range —
        // sample_channel() already treats out-of-image taps as zero, so for
        // any coordinate that would actually be read the clamp is a no-op.
        constexpr float kMaxSampleCoord = 8.0e6f;  // < INT_MAX and exact in float32

        float sanitize_sample_coord(float value) noexcept
        {
            if (!std::isfinite(value))
                return 0.0f;
            return std::clamp(value, -kMaxSampleCoord, kMaxSampleCoord);
        }
    }

    CropBatch prepare_crop_batch(
        std::span<const std::uint8_t> image_rgb,
        std::size_t height,
        std::size_t width,
        std::span<const float> bboxes_xyxy,
        float padding,
        std::optional<std::span<const float>> camera_intrinsics
    )
    {
        if (height == 0 || width == 0)
            throw std::runtime_error("Image dimensions must be positive");

        if (width > std::numeric_limits<std::size_t>::max() / height / 3 ||
            image_rgb.size() != height * width * 3)
            throw std::runtime_error("image_rgb size does not match H * W * 3");

        if (!std::isfinite(padding) || padding <= 0.0f)
            throw std::runtime_error("padding must be finite and positive");

        if (bboxes_xyxy.empty() || bboxes_xyxy.size() % 4 != 0)
            throw std::runtime_error("bboxes_xyxy must have length N * 4 (N >= 1)");

        for (const float v : bboxes_xyxy)
        {
            if (!std::isfinite(v))
                throw std::runtime_error("Bounding boxes contain NaN or infinity");
        }

        std::array<float, 9> k_mat{};
        if (!camera_intrinsics.has_value())
        {
            const float focal = std::sqrt(
                static_cast<float>(height * height + width * width)
            );
            k_mat = {
                focal, 0.0f, static_cast<float>(width) * 0.5f,
                0.0f, focal, static_cast<float>(height) * 0.5f,
                0.0f, 0.0f, 1.0f
            };
        }
        else
        {
            const auto k = *camera_intrinsics;
            if (k.size() != 9)
                throw std::runtime_error("camera_intrinsics must have 9 elements (3x3)");
            for (const float v : k)
            {
                if (!std::isfinite(v))
                    throw std::runtime_error("camera_intrinsics contains NaN or infinity");
            }
            if (k[0] <= 0.0f || k[4] <= 0.0f || std::abs(k[8] - 1.0f) > 1.0e-5f)
                throw std::runtime_error("camera_intrinsics must be a finite pinhole 3x3 matrix");
            std::copy_n(k.begin(), 9, k_mat.begin());
        }

        const std::size_t batch_size = bboxes_xyxy.size() / 4;
        CropBatch batch;
        batch.batch_size = batch_size;
        batch.images.resize(batch_size * 3 * kImageSize * kImageSize);
        batch.bbox_center.resize(batch_size * 2);
        batch.bbox_scale.resize(batch_size * 2);
        batch.affine.assign(batch_size * 6, 0.0f);
        batch.camera_intrinsics.resize(batch_size * 9);

        const auto sample_channel = [&](int sy, int sx, std::size_t c) noexcept -> float
        {
            if (sy < 0 || sx < 0 ||
                static_cast<std::size_t>(sy) >= height ||
                static_cast<std::size_t>(sx) >= width)
            {
                return 0.0f;
            }
            const std::size_t idx =
                (static_cast<std::size_t>(sy) * width + static_cast<std::size_t>(sx)) * 3 + c;
            return static_cast<float>(image_rgb[idx]);
        };

        for (std::size_t b = 0; b < batch_size; ++b)
        {
            const float x1 = bboxes_xyxy[b * 4 + 0];
            const float y1 = bboxes_xyxy[b * 4 + 1];
            const float x2 = bboxes_xyxy[b * 4 + 2];
            const float y2 = bboxes_xyxy[b * 4 + 3];

            const float raw_w = (x2 - x1) * padding;
            const float raw_h = (y2 - y1) * padding;
            if (raw_w <= 0.0f || raw_h <= 0.0f)
                throw std::runtime_error("Bounding boxes must have positive width and height");

            const float cx = (x1 + x2) * 0.5f;
            const float cy = (y1 + y2) * 0.5f;
            const float side = std::max(raw_h, raw_w / 0.75f);
            const float factor = static_cast<float>(kImageSize) / side;
            const float tx = static_cast<float>(kImageSize) * 0.5f - cx * factor;
            const float ty = static_cast<float>(kImageSize) * 0.5f - cy * factor;

            batch.bbox_center[b * 2 + 0] = cx;
            batch.bbox_center[b * 2 + 1] = cy;
            batch.bbox_scale[b * 2 + 0] = side;
            batch.bbox_scale[b * 2 + 1] = side;

            batch.affine[b * 6 + 0] = factor;
            batch.affine[b * 6 + 2] = tx;
            batch.affine[b * 6 + 4] = factor;
            batch.affine[b * 6 + 5] = ty;

            std::copy_n(k_mat.begin(), 9, batch.camera_intrinsics.data() + b * 9);

            constexpr std::size_t plane = kImageSize * kImageSize;
            float* dst_base = batch.images.data() + b * 3 * plane;

            for (std::size_t dy = 0; dy < kImageSize; ++dy)
            {
                const float sy = sanitize_sample_coord(
                    (static_cast<float>(dy) - ty) / factor
                );
                const float fy_floor = std::floor(sy);
                const int y0 = static_cast<int>(fy_floor);
                const int y1_i = y0 + 1;
                const float wy1 = sy - fy_floor;
                const float wy0 = 1.0f - wy1;

                for (std::size_t dx = 0; dx < kImageSize; ++dx)
                {
                    const float sx = sanitize_sample_coord(
                        (static_cast<float>(dx) - tx) / factor
                    );
                    const float fx_floor = std::floor(sx);
                    const int x0 = static_cast<int>(fx_floor);
                    const int x1_i = x0 + 1;
                    const float wx1 = sx - fx_floor;
                    const float wx0 = 1.0f - wx1;

                    const std::size_t pixel_off = dy * kImageSize + dx;
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        const float v00 = sample_channel(y0, x0, c);
                        const float v10 = sample_channel(y0, x1_i, c);
                        const float v01 = sample_channel(y1_i, x0, c);
                        const float v11 = sample_channel(y1_i, x1_i, c);

                        const float interp =
                            wy0 * (wx0 * v00 + wx1 * v10) +
                            wy1 * (wx0 * v01 + wx1 * v11);

                        const long rounded = std::lround(std::clamp(interp, 0.0f, 255.0f));
                        dst_base[c * plane + pixel_off] =
                            static_cast<float>(rounded) / 255.0f;
                    }
                }
            }
        }

        return batch;
    }

    std::vector<std::uint16_t> backbone_input(const CropBatch& batch)
    {
        static_assert(kImageSize - 2 * kBackboneTrim == kBackboneWidth);
        const std::size_t src_plane = kImageSize * kImageSize;
        const std::size_t dst_plane = kImageSize * kBackboneWidth;

        std::vector<std::uint16_t> out(batch.batch_size * 3 * dst_plane);

        for (std::size_t b = 0; b < batch.batch_size; ++b)
        {
            for (std::size_t c = 0; c < 3; ++c)
            {
                const float mean = kImageMean[c];
                const float inv_std = 1.0f / kImageStd[c];
                const float* src_ch = batch.images.data() + (b * 3 + c) * src_plane;
                std::uint16_t* dst_ch = out.data() + (b * 3 + c) * dst_plane;

                for (std::size_t y = 0; y < kImageSize; ++y)
                {
                    const float* src_row = src_ch + y * kImageSize + kBackboneTrim;
                    std::uint16_t* dst_row = dst_ch + y * kBackboneWidth;
                    for (std::size_t x = 0; x < kBackboneWidth; ++x)
                        dst_row[x] = float_to_fp16((src_row[x] - mean) * inv_std);
                }
            }
        }

        return out;
    }

    std::vector<float> ray_condition(const CropBatch& batch)
    {
        const std::size_t plane = kImageSize * kBackboneWidth;
        std::vector<float> out(batch.batch_size * 2 * plane);

        for (std::size_t b = 0; b < batch.batch_size; ++b)
        {
            const float* aff = batch.affine.data() + b * 6;
            const float* k = batch.camera_intrinsics.data() + b * 9;

            const float ax = aff[0];
            const float ay = aff[4];
            const float tx = aff[2];
            const float ty = aff[5];
            const float fx = k[0];
            const float fy = k[4];
            const float cx = k[2];
            const float cy = k[5];

            float* dst_x = out.data() + (b * 2 + 0) * plane;
            float* dst_y = out.data() + (b * 2 + 1) * plane;

            for (std::size_t y = 0; y < kImageSize; ++y)
            {
                const float full_y = static_cast<float>(y) / ay - ty / ay;
                const float ray_y = (full_y - cy) / fy;

                for (std::size_t x = 0; x < kBackboneWidth; ++x)
                {
                    const float dx = static_cast<float>(x + kBackboneTrim);
                    const float full_x = dx / ax - tx / ax;
                    const std::size_t idx = y * kBackboneWidth + x;
                    dst_x[idx] = (full_x - cx) / fx;
                    dst_y[idx] = ray_y;
                }
            }
        }

        return out;
    }

    std::vector<float> decoder_condition(const CropBatch& batch)
    {
        std::vector<float> out(batch.batch_size * 3);

        for (std::size_t b = 0; b < batch.batch_size; ++b)
        {
            const float* k = batch.camera_intrinsics.data() + b * 9;
            const float focal = k[0];
            const float cx = k[2];
            const float cy = k[5];

            out[b * 3 + 0] = (batch.bbox_center[b * 2 + 0] - cx) / focal;
            out[b * 3 + 1] = (batch.bbox_center[b * 2 + 1] - cy) / focal;
            out[b * 3 + 2] = batch.bbox_scale[b * 2 + 0] / focal;
        }

        return out;
    }

    std::vector<float> full_to_crop(
        const CropBatch& batch,
        std::span<const float> points_xy,
        std::size_t point_count
    )
    {
        if (points_xy.size() != batch.batch_size * point_count * 2)
            throw std::runtime_error("points_xy size does not match batch_size * point_count * 2");

        std::vector<float> out(points_xy.size());
        const float inv_size = 1.0f / static_cast<float>(kImageSize);

        for (std::size_t b = 0; b < batch.batch_size; ++b)
        {
            const float* aff = batch.affine.data() + b * 6;
            const float* src = points_xy.data() + b * point_count * 2;
            float* dst = out.data() + b * point_count * 2;

            for (std::size_t p = 0; p < point_count; ++p)
            {
                const float x = src[p * 2 + 0];
                const float y = src[p * 2 + 1];
                const float tx = aff[0] * x + aff[1] * y + aff[2];
                const float ty = aff[3] * x + aff[4] * y + aff[5];
                dst[p * 2 + 0] = tx * inv_size - 0.5f;
                dst[p * 2 + 1] = ty * inv_size - 0.5f;
            }
        }

        return out;
    }

    CameraProjection project_camera(
        std::span<const float> pred_cam,
        std::span<const float> pred_keypoints_3d,
        std::size_t keypoint_count,
        const CropBatch& batch,
        float default_scale_factor
    )
    {
        if (pred_cam.size() != batch.batch_size * 3)
            throw std::runtime_error("pred_cam size does not match batch_size * 3");
        if (pred_keypoints_3d.size() != batch.batch_size * keypoint_count * 3)
            throw std::runtime_error("pred_keypoints_3d size does not match batch_size * K * 3");

        CameraProjection result;
        result.pred_cam_t.resize(batch.batch_size * 3);
        result.focal_length.resize(batch.batch_size);
        result.pred_keypoints_2d.resize(batch.batch_size * keypoint_count * 2);
        result.pred_keypoints_2d_depth.resize(batch.batch_size * keypoint_count);

        for (std::size_t b = 0; b < batch.batch_size; ++b)
        {
            const float scale = -pred_cam[b * 3 + 0];
            const float tx = pred_cam[b * 3 + 1];
            const float ty = -pred_cam[b * 3 + 2];

            const float* k = batch.camera_intrinsics.data() + b * 9;
            const float focal = k[0];
            const float box_scale = batch.bbox_scale[b * 2 + 0];
            const float denom = box_scale * scale * default_scale_factor + 1e-8f;

            const float depth = 2.0f * focal / denom;
            const float corr_x = 2.0f * (batch.bbox_center[b * 2 + 0] - k[2]) / denom;
            const float corr_y = 2.0f * (batch.bbox_center[b * 2 + 1] - k[5]) / denom;

            const float cam_tx = tx + corr_x;
            const float cam_ty = ty + corr_y;
            const float cam_tz = depth;

            result.pred_cam_t[b * 3 + 0] = cam_tx;
            result.pred_cam_t[b * 3 + 1] = cam_ty;
            result.pred_cam_t[b * 3 + 2] = cam_tz;
            result.focal_length[b] = focal;

            const float* kp3 = pred_keypoints_3d.data() + b * keypoint_count * 3;
            float* kp2 = result.pred_keypoints_2d.data() + b * keypoint_count * 2;
            float* kp_d = result.pred_keypoints_2d_depth.data() + b * keypoint_count;

            for (std::size_t p = 0; p < keypoint_count; ++p)
            {
                const float X = kp3[p * 3 + 0] + cam_tx;
                const float Y = kp3[p * 3 + 1] + cam_ty;
                const float Z = kp3[p * 3 + 2] + cam_tz;

                const float nx = X / Z;
                const float ny = Y / Z;

                kp2[p * 2 + 0] = k[0] * nx + k[1] * ny + k[2];
                kp2[p * 2 + 1] = k[3] * nx + k[4] * ny + k[5];
                kp_d[p] = Z;
            }
        }

        result.pred_keypoints_2d_cropped = full_to_crop(
            batch, result.pred_keypoints_2d, keypoint_count
        );
        return result;
    }

    std::vector<std::uint8_t> flip_rgb_horizontal(
        std::span<const std::uint8_t> image_rgb,
        std::size_t height,
        std::size_t width
    )
    {
        if (height == 0 || width == 0)
            throw std::runtime_error("Image dimensions must be positive");
        if (width > std::numeric_limits<std::size_t>::max() / height / 3 ||
            image_rgb.size() != height * width * 3)
            throw std::runtime_error("image_rgb size does not match H * W * 3");

        std::vector<std::uint8_t> out(image_rgb.size());
        for (std::size_t y = 0; y < height; ++y)
        {
            const std::uint8_t* src_row = image_rgb.data() + y * width * 3;
            std::uint8_t* dst_row = out.data() + y * width * 3;
            for (std::size_t x = 0; x < width; ++x)
            {
                const std::size_t sx = width - 1 - x;
                dst_row[x * 3 + 0] = src_row[sx * 3 + 0];
                dst_row[x * 3 + 1] = src_row[sx * 3 + 1];
                dst_row[x * 3 + 2] = src_row[sx * 3 + 2];
            }
        }
        return out;
    }

    HandBoxes hand_boxes_from_tokens(
        std::span<const float> normalized_boxes,
        const CropBatch& body_batch
    )
    {
        if (normalized_boxes.size() != body_batch.batch_size * 8)
            throw std::runtime_error("hand boxes must have length batch_size * 2 * 4");

        HandBoxes result;
        result.left_xyxy.resize(body_batch.batch_size * 4);
        result.right_xyxy.resize(body_batch.batch_size * 4);

        constexpr float kImgSize = static_cast<float>(kImageSize);

        for (std::size_t b = 0; b < body_batch.batch_size; ++b)
        {
            const float factor = body_batch.affine[b * 6 + 0];
            const float tx = body_batch.affine[b * 6 + 2];
            const float ty = body_batch.affine[b * 6 + 5];

            auto decode_hand = [&](std::size_t hand_idx, std::vector<float>& dst)
            {
                const float* box = normalized_boxes.data() + (b * 2 + hand_idx) * 4;
                const float cx = box[0] * kImgSize;
                const float cy = box[1] * kImgSize;
                const float side = std::max(box[2] * kImgSize, box[3] * kImgSize);

                const float full_cx = (cx - tx) / factor;
                const float full_cy = (cy - ty) / factor;
                const float half_s = (side / factor) * 0.5f;

                dst[b * 4 + 0] = full_cx - half_s;
                dst[b * 4 + 1] = full_cy - half_s;
                dst[b * 4 + 2] = full_cx + half_s;
                dst[b * 4 + 3] = full_cy + half_s;
            };

            decode_hand(0, result.left_xyxy);
            decode_hand(1, result.right_xyxy);
        }

        return result;
    }
}
