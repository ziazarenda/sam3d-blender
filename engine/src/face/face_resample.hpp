#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace face
{
    // Describes how a letterboxed square maps back onto the source image.
    struct LetterboxPadding
    {
        float left = 0.0f;          // fraction of the square occupied by the left border
        float top = 0.0f;           // fraction of the square occupied by the top border
        float width_scale = 1.0f;   // fraction of the square covered by the image width
        float height_scale = 1.0f;  // fraction of the square covered by the image height
    };

    // Bilinear resample of an RGB24 source image into a square destination
    // buffer. `m` maps destination pixel coordinates to source pixel
    // coordinates; samples outside the source are black.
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
    );

    // MediaPipe "FIT" letterbox (see PadRoi in image_to_tensor_utils.cc):
    // the image keeps its aspect ratio, is centred in a square and the
    // remaining border is black.
    std::vector<std::uint8_t> letterbox_square(
        std::span<const std::uint8_t> src_rgb,
        std::size_t src_height,
        std::size_t src_width,
        std::size_t dst_size,
        LetterboxPadding& padding
    );

    // Maps a coordinate expressed in the letterboxed square back to the
    // source image, both in normalized [0, 1] units.
    void unletterbox_point(
        const LetterboxPadding& padding,
        float& x,
        float& y
    ) noexcept;
}
