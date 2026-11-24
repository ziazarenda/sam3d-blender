#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace inference
{
    struct RgbImage
    {
        std::size_t width = 0;
        std::size_t height = 0;
        std::vector<std::uint8_t> pixels;  // RGB24, size = width * height * 3
    };

    int parse_jpeg_exif_orientation(
        std::span<const std::uint8_t> encoded
    ) noexcept;

    RgbImage apply_exif_orientation(
        const RgbImage& image,
        int orientation
    );

    RgbImage load_image(const std::filesystem::path& path);

    // Decodes an encoded image (JPEG, PNG, ...) already held in memory.
    // `source` names the payload in error messages: a file path for
    // load_image(), "image_b64" for the worker's base64 requests.
    RgbImage load_image_from_memory(
        std::span<const std::uint8_t> encoded,
        std::string_view source
    );
    RgbImage load_ppm(const std::filesystem::path& path);
    void save_ppm(const std::filesystem::path& path, const RgbImage& image);
}
