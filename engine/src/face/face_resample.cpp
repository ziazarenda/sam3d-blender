#include "face/face_resample.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace face
{
    std::vector<std::uint8_t> resample_affine(
        std::span<const std::uint8_t> src_rgb,
        std::size_t src_height,
        std::size_t src_width,
        float m00,
        float m01,
        float m02,
        float m10,
        float m11,
        float m12,
        std::size_t dst_size
    )
    {
        if (src_height == 0 || src_width == 0)
            throw std::runtime_error("Source image dimensions must be positive");
        if (src_width > std::numeric_limits<std::size_t>::max() / src_height / 3 ||
            src_rgb.size() != src_height * src_width * 3)
            throw std::runtime_error("src_rgb size does not match height * width * 3");

        std::vector<std::uint8_t> dst(dst_size * dst_size * 3, 0);

        for (std::size_t dy = 0; dy < dst_size; ++dy)
        {
            const float fy = static_cast<float>(dy);

            for (std::size_t dx = 0; dx < dst_size; ++dx)
            {
                const float fx = static_cast<float>(dx);
                const float sx = m00 * fx + m01 * fy + m02;
                const float sy = m10 * fx + m11 * fy + m12;
                const float x0f = std::floor(sx);
                const float y0f = std::floor(sy);
                const long long x0 = static_cast<long long>(x0f);
                const long long y0 = static_cast<long long>(y0f);
                const float wx1 = sx - x0f;
                const float wy1 = sy - y0f;
                const float wx0 = 1.0f - wx1;
                const float wy0 = 1.0f - wy1;

                float acc[3] = {0.0f, 0.0f, 0.0f};

                for (std::size_t dyi = 0; dyi < 2; ++dyi)
                {
                    const long long yy = y0 + static_cast<long long>(dyi);
                    if (yy < 0 || yy >= static_cast<long long>(src_height))
                        continue;

                    const float wy = dyi == 0 ? wy0 : wy1;

                    for (std::size_t dxi = 0; dxi < 2; ++dxi)
                    {
                        const long long xx = x0 + static_cast<long long>(dxi);
                        if (xx < 0 || xx >= static_cast<long long>(src_width))
                            continue;

                        const float wx = dxi == 0 ? wx0 : wx1;
                        const float weight = wx * wy;
                        const std::size_t idx =
                            (static_cast<std::size_t>(yy) * src_width +
                             static_cast<std::size_t>(xx)) * 3;

                        acc[0] += weight * static_cast<float>(src_rgb[idx]);
                        acc[1] += weight * static_cast<float>(src_rgb[idx + 1]);
                        acc[2] += weight * static_cast<float>(src_rgb[idx + 2]);
                    }
                }

                const std::size_t out = (dy * dst_size + dx) * 3;
                for (std::size_t c = 0; c < 3; ++c)
                {
                    const float rounded = std::nearbyint(acc[c]);
                    dst[out + c] = static_cast<std::uint8_t>(
                        std::clamp(rounded, 0.0f, 255.0f)
                    );
                }
            }
        }

        return dst;
    }

    std::vector<std::uint8_t> letterbox_square(
        std::span<const std::uint8_t> src_rgb,
        std::size_t src_height,
        std::size_t src_width,
        std::size_t dst_size,
        LetterboxPadding& padding
    )
    {
        if (src_height == 0 || src_width == 0)
            throw std::runtime_error("Source image dimensions must be positive");

        const float scale = static_cast<float>(dst_size) /
            static_cast<float>(std::max(src_height, src_width));
        const float scaled_w = static_cast<float>(src_width) * scale;
        const float scaled_h = static_cast<float>(src_height) * scale;
        const float offset_x = (static_cast<float>(dst_size) - scaled_w) * 0.5f;
        const float offset_y = (static_cast<float>(dst_size) - scaled_h) * 0.5f;

        // dst -> src: src = (dst - offset) / scale
        const float inv_scale = 1.0f / scale;
        auto out = resample_affine(
            src_rgb,
            src_height,
            src_width,
            inv_scale,
            0.0f,
            -offset_x * inv_scale,
            0.0f,
            inv_scale,
            -offset_y * inv_scale,
            dst_size
        );

        padding.left = offset_x / static_cast<float>(dst_size);
        padding.top = offset_y / static_cast<float>(dst_size);
        padding.width_scale = scaled_w / static_cast<float>(dst_size);
        padding.height_scale = scaled_h / static_cast<float>(dst_size);

        return out;
    }

    void unletterbox_point(
        const LetterboxPadding& padding,
        float& x,
        float& y
    ) noexcept
    {
        x = (x - padding.left) / padding.width_scale;
        y = (y - padding.top) / padding.height_scale;
    }
}
