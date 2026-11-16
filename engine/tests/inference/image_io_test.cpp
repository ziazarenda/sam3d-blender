#include "inference/image_io.hpp"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
    std::uint8_t pixel_id(const inference::RgbImage& img, std::size_t x, std::size_t y)
    {
        return img.pixels[(y * img.width + x) * 3];
    }

    void expect_eq(std::size_t actual, std::size_t expected, const char* label)
    {
        if (actual != expected)
        {
            throw std::runtime_error(
                std::string(label) + ": expected " + std::to_string(expected) +
                ", got " + std::to_string(actual)
            );
        }
    }
}

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "Usage: image_io_test <pixel_1x1.png>" << std::endl;
        return 2;
    }

    const auto ppm_path = std::filesystem::temp_directory_path() / "sam3d_blender_ppm_test.ppm";

    try
    {
        // 1. PNG decode
        const auto img = inference::load_image(argv[1]);
        expect_eq(img.width, 1, "png width");
        expect_eq(img.height, 1, "png height");
        expect_eq(img.pixels.size(), 3, "png bytes");
        expect_eq(img.pixels[0], 255, "png R");
        expect_eq(img.pixels[1], 0, "png G");
        expect_eq(img.pixels[2], 128, "png B");

        // 2. EXIF orientations on 3x2 asymmetric image:
        // [1, 2, 3]
        // [4, 5, 6]
        inference::RgbImage src;
        src.width = 3;
        src.height = 2;
        src.pixels = {
            1, 0, 0,  2, 0, 0,  3, 0, 0,
            4, 0, 0,  5, 0, 0,  6, 0, 0
        };

        const auto r90 = inference::apply_exif_orientation(src, 6);
        expect_eq(r90.width, 2, "orient 6 width");
        expect_eq(r90.height, 3, "orient 6 height");
        expect_eq(pixel_id(r90, 0, 0), 4, "orient 6 (0,0)");
        expect_eq(pixel_id(r90, 1, 0), 1, "orient 6 (1,0)");
        expect_eq(pixel_id(r90, 1, 2), 3, "orient 6 (1,2)");

        const auto r270 = inference::apply_exif_orientation(src, 8);
        expect_eq(r270.width, 2, "orient 8 width");
        expect_eq(r270.height, 3, "orient 8 height");
        expect_eq(pixel_id(r270, 0, 0), 3, "orient 8 (0,0)");
        expect_eq(pixel_id(r270, 1, 0), 6, "orient 8 (1,0)");
        expect_eq(pixel_id(r270, 0, 2), 1, "orient 8 (0,2)");

        const auto r180 = inference::apply_exif_orientation(src, 3);
        expect_eq(r180.width, 3, "orient 3 width");
        expect_eq(r180.height, 2, "orient 3 height");
        expect_eq(pixel_id(r180, 0, 0), 6, "orient 3 (0,0)");
        expect_eq(pixel_id(r180, 2, 1), 1, "orient 3 (2,1)");

        // 3. Synthetic JPEG SOI + APP1 Exif ("II" orient=6, "MM" orient=8, truncated fallback=1)
        const std::vector<std::uint8_t> jpeg_ii{
            0xFF, 0xD8,
            0xFF, 0xE1, 0x00, 0x20,
            0x45, 0x78, 0x69, 0x66, 0x00, 0x00,
            0x49, 0x49, 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00,
            0x01, 0x00,
            0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00,
            0xFF, 0xD9
        };
        expect_eq(
            static_cast<std::size_t>(inference::parse_jpeg_exif_orientation(jpeg_ii)),
            6,
            "EXIF II orient 6"
        );

        const std::vector<std::uint8_t> jpeg_mm{
            0xFF, 0xD8,
            0xFF, 0xE1, 0x00, 0x20,
            0x45, 0x78, 0x69, 0x66, 0x00, 0x00,
            0x4D, 0x4D, 0x00, 0x2A, 0x00, 0x00, 0x00, 0x08,
            0x00, 0x01,
            0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x08, 0x00, 0x00,
            0xFF, 0xD9
        };
        expect_eq(
            static_cast<std::size_t>(inference::parse_jpeg_exif_orientation(jpeg_mm)),
            8,
            "EXIF MM orient 8"
        );

        const std::vector<std::uint8_t> bad{0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0xFF};
        expect_eq(
            static_cast<std::size_t>(inference::parse_jpeg_exif_orientation(bad)),
            1,
            "truncated EXIF fallback"
        );

        // 4. PPM P6 round-trip with leading whitespace bytes in pixel payload
        inference::RgbImage ppm_src;
        ppm_src.width = 2;
        ppm_src.height = 2;
        ppm_src.pixels = {
            0x20, 0x0A, 0xFF,  0x00, 0x7F, 0x10,
            0x09, 0x0D, 0x42,  0xAA, 0xBB, 0xCC
        };
        inference::save_ppm(ppm_path, ppm_src);
        const auto ppm_loaded = inference::load_ppm(ppm_path);
        const auto ppm_stbi = inference::load_image(ppm_path);
        std::filesystem::remove(ppm_path);

        if (ppm_loaded.width != ppm_src.width ||
            ppm_loaded.height != ppm_src.height ||
            ppm_loaded.pixels != ppm_src.pixels)
        {
            throw std::runtime_error("PPM round-trip pixel mismatch");
        }

        if (ppm_stbi.width != ppm_src.width ||
            ppm_stbi.height != ppm_src.height ||
            ppm_stbi.pixels != ppm_src.pixels)
        {
            throw std::runtime_error("load_image(PPM) pixel mismatch");
        }

        std::cout << "Image IO tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::filesystem::remove(ppm_path);
        std::cerr << "Image IO test failed: " << error.what() << std::endl;
        return 1;
    }
}
