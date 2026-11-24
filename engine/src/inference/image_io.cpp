#include "inference/image_io.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_TGA
#define STBI_ONLY_PNM
#define STBI_NO_STDIO
#include "stb_image.h"

#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace inference
{
    namespace
    {
        std::uint16_t read_u16(
            std::span<const std::uint8_t> buf,
            std::size_t off,
            bool little_endian
        ) noexcept
        {
            if (little_endian)
            {
                return static_cast<std::uint16_t>(buf[off]) |
                       (static_cast<std::uint16_t>(buf[off + 1]) << 8);
            }
            return (static_cast<std::uint16_t>(buf[off]) << 8) |
                   static_cast<std::uint16_t>(buf[off + 1]);
        }

        std::uint32_t read_u32(
            std::span<const std::uint8_t> buf,
            std::size_t off,
            bool little_endian
        ) noexcept
        {
            if (little_endian)
            {
                return static_cast<std::uint32_t>(buf[off]) |
                       (static_cast<std::uint32_t>(buf[off + 1]) << 8) |
                       (static_cast<std::uint32_t>(buf[off + 2]) << 16) |
                       (static_cast<std::uint32_t>(buf[off + 3]) << 24);
            }
            return (static_cast<std::uint32_t>(buf[off]) << 24) |
                   (static_cast<std::uint32_t>(buf[off + 1]) << 16) |
                   (static_cast<std::uint32_t>(buf[off + 2]) << 8) |
                   static_cast<std::uint32_t>(buf[off + 3]);
        }

        int parse_tiff_orientation(std::span<const std::uint8_t> tiff) noexcept
        {
            if (tiff.size() < 8)
                return 1;

            bool little_endian = false;
            if (tiff[0] == 0x49 && tiff[1] == 0x49)
                little_endian = true;   // "II"
            else if (tiff[0] == 0x4D && tiff[1] == 0x4D)
                little_endian = false;  // "MM"
            else
                return 1;

            if (read_u16(tiff, 2, little_endian) != 42)
                return 1;

            const std::uint32_t ifd0 = read_u32(tiff, 4, little_endian);
            if (ifd0 > tiff.size() || tiff.size() - ifd0 < 2)
                return 1;

            const std::uint16_t count = read_u16(tiff, ifd0, little_endian);
            const std::size_t entries_start = static_cast<std::size_t>(ifd0) + 2;

            for (std::uint16_t i = 0; i < count; ++i)
            {
                const std::size_t ent = entries_start + static_cast<std::size_t>(i) * 12;
                if (ent > tiff.size() || tiff.size() - ent < 12)
                    break;

                const std::uint16_t tag = read_u16(tiff, ent + 0, little_endian);
                const std::uint16_t type = read_u16(tiff, ent + 2, little_endian);
                const std::uint32_t cnt = read_u32(tiff, ent + 4, little_endian);

                if (tag == 0x0112 && type == 3 && cnt == 1)
                {
                    const int orient = static_cast<int>(read_u16(tiff, ent + 8, little_endian));
                    if (orient >= 1 && orient <= 8)
                        return orient;
                    return 1;
                }
            }

            return 1;
        }

        std::string next_ppm_token(std::ifstream& in)
        {
            char c = 0;
            while (in.get(c))
            {
                if (std::isspace(static_cast<unsigned char>(c)) != 0)
                    continue;
                if (c == '#')
                {
                    while (in.get(c) && c != '\n')
                    {
                    }
                    continue;
                }
                break;
            }

            if (!in)
                throw std::runtime_error("Unexpected EOF while reading PPM header");

            std::string token(1, c);
            while (in.get(c))
            {
                if (std::isspace(static_cast<unsigned char>(c)) != 0)
                {
                    // Put back the trailing whitespace so the caller controls exact
                    // single-byte consumption after maxval.
                    in.unget();
                    break;
                }
                if (c == '#')
                {
                    while (in.get(c) && c != '\n')
                    {
                    }
                    break;
                }
                token.push_back(c);
            }
            return token;
        }

        std::size_t parse_positive_size(const std::string& token, const char* label)
        {
            std::size_t idx = 0;
            const unsigned long long val = std::stoull(token, &idx);
            if (idx != token.size() || val == 0 ||
                val > std::numeric_limits<std::size_t>::max())
            {
                throw std::runtime_error(std::string("Invalid PPM ") + label + ": " + token);
            }
            return static_cast<std::size_t>(val);
        }
    }

    int parse_jpeg_exif_orientation(
        std::span<const std::uint8_t> encoded
    ) noexcept
    {
        if (encoded.size() < 4 || encoded[0] != 0xFF || encoded[1] != 0xD8)
            return 1;

        std::size_t pos = 2;
        while (pos < encoded.size())
        {
            while (pos < encoded.size() && encoded[pos] == 0xFF)
                ++pos;
            if (pos >= encoded.size())
                break;

            const std::uint8_t marker = encoded[pos++];
            if (marker == 0xD9 || marker == 0xDA)
                break;
            if (marker == 0x00 || (marker >= 0xD0 && marker <= 0xD8))
                continue;

            if (encoded.size() - pos < 2)
                break;

            const std::uint16_t seg_len =
                (static_cast<std::uint16_t>(encoded[pos]) << 8) |
                static_cast<std::uint16_t>(encoded[pos + 1]);
            if (seg_len < 2 || encoded.size() - pos < seg_len)
                break;

            if (marker == 0xE1 && seg_len >= 8)
            {
                const auto payload = encoded.subspan(pos + 2, seg_len - 2);
                if (payload.size() >= 6 &&
                    payload[0] == 0x45 && payload[1] == 0x78 &&
                    payload[2] == 0x69 && payload[3] == 0x66 &&
                    payload[4] == 0x00 && payload[5] == 0x00)
                {
                    return parse_tiff_orientation(payload.subspan(6));
                }
            }

            pos += seg_len;
        }

        return 1;
    }

    RgbImage apply_exif_orientation(
        const RgbImage& image,
        int orientation
    )
    {
        if (orientation <= 1 || orientation > 8)
            return image;

        const std::size_t src_w = image.width;
        const std::size_t src_h = image.height;
        if (src_w == 0 || src_h == 0 ||
            src_w > std::numeric_limits<std::size_t>::max() / src_h / 3 ||
            image.pixels.size() != src_w * src_h * 3)
        {
            throw std::runtime_error("Invalid RgbImage dimensions for EXIF orientation");
        }

        const bool swap_wh = orientation >= 5;
        RgbImage out;
        out.width = swap_wh ? src_h : src_w;
        out.height = swap_wh ? src_w : src_h;
        out.pixels.resize(out.width * out.height * 3);

        for (std::size_t dy = 0; dy < out.height; ++dy)
        {
            for (std::size_t dx = 0; dx < out.width; ++dx)
            {
                std::size_t sx = dx;
                std::size_t sy = dy;

                switch (orientation)
                {
                    case 2:
                        sx = src_w - 1 - dx;
                        sy = dy;
                        break;
                    case 3:
                        sx = src_w - 1 - dx;
                        sy = src_h - 1 - dy;
                        break;
                    case 4:
                        sx = dx;
                        sy = src_h - 1 - dy;
                        break;
                    case 5:
                        sx = dy;
                        sy = dx;
                        break;
                    case 6:
                        sx = dy;
                        sy = src_h - 1 - dx;
                        break;
                    case 7:
                        sx = src_w - 1 - dy;
                        sy = src_h - 1 - dx;
                        break;
                    case 8:
                        sx = src_w - 1 - dy;
                        sy = dx;
                        break;
                    default:
                        break;
                }

                const std::size_t src_idx = (sy * src_w + sx) * 3;
                const std::size_t dst_idx = (dy * out.width + dx) * 3;
                out.pixels[dst_idx + 0] = image.pixels[src_idx + 0];
                out.pixels[dst_idx + 1] = image.pixels[src_idx + 1];
                out.pixels[dst_idx + 2] = image.pixels[src_idx + 2];
            }
        }

        return out;
    }

    RgbImage load_image(const std::filesystem::path& path)
    {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec) || ec)
            throw std::runtime_error("Image file is missing or not regular: " + path.string());

        const auto file_bytes = std::filesystem::file_size(path, ec);
        if (ec || file_bytes == 0 ||
            file_bytes > static_cast<std::uintmax_t>(std::numeric_limits<int>::max()))
        {
            throw std::runtime_error("Unsupported image file size: " + path.string());
        }

        std::ifstream in(path, std::ios::binary);
        if (!in)
            throw std::runtime_error("Cannot open image file: " + path.string());

        std::vector<stbi_uc> encoded(static_cast<std::size_t>(file_bytes));
        in.read(
            reinterpret_cast<char*>(encoded.data()),
            static_cast<std::streamsize>(encoded.size())
        );
        if (!in)
            throw std::runtime_error("Failed reading image file: " + path.string());

        return load_image_from_memory(encoded, path.string());
    }

    RgbImage load_image_from_memory(
        std::span<const std::uint8_t> encoded,
        std::string_view source
    )
    {
        if (encoded.empty())
            throw std::runtime_error(
                "Cannot decode image from memory (" + std::string(source) + "): no data"
            );
        if (encoded.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error(
                "Unsupported image payload size (" + std::string(source) + ")"
            );

        const int orientation = parse_jpeg_exif_orientation(encoded);

        int w = 0;
        int h = 0;
        int channels = 0;
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> decoded(
            stbi_load_from_memory(
                encoded.data(),
                static_cast<int>(encoded.size()),
                &w,
                &h,
                &channels,
                3
            ),
            stbi_image_free
        );

        if (!decoded || w <= 0 || h <= 0)
        {
            const char* reason = stbi_failure_reason();
            throw std::runtime_error(
                "Failed to decode image " + std::string(source) + ": " +
                (reason ? reason : "unknown error")
            );
        }

        RgbImage img;
        img.width = static_cast<std::size_t>(w);
        img.height = static_cast<std::size_t>(h);
        if (img.width > std::numeric_limits<std::size_t>::max() / img.height / 3)
            throw std::runtime_error("Decoded image dimensions overflow size_t");

        const std::size_t byte_count = img.width * img.height * 3;
        img.pixels.assign(decoded.get(), decoded.get() + byte_count);
        return apply_exif_orientation(img, orientation);
    }

    RgbImage load_ppm(const std::filesystem::path& path)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            throw std::runtime_error("Cannot open PPM file: " + path.string());

        const std::string magic = next_ppm_token(in);
        if (magic != "P6")
            throw std::runtime_error("Only binary P6 PPM is supported, got: " + magic);

        const std::size_t width = parse_positive_size(next_ppm_token(in), "width");
        const std::size_t height = parse_positive_size(next_ppm_token(in), "height");
        const std::size_t maxval = parse_positive_size(next_ppm_token(in), "maxval");
        if (maxval != 255)
            throw std::runtime_error("PPM maxval must be 255, got: " + std::to_string(maxval));

        char sep = 0;
        if (!in.get(sep) || std::isspace(static_cast<unsigned char>(sep)) == 0)
            throw std::runtime_error("Expected whitespace separator after PPM maxval");

        if (width > std::numeric_limits<std::size_t>::max() / height / 3)
            throw std::runtime_error("PPM image dimensions overflow size_t");

        const std::size_t byte_count = width * height * 3;
        RgbImage img;
        img.width = width;
        img.height = height;
        img.pixels.resize(byte_count);

        in.read(
            reinterpret_cast<char*>(img.pixels.data()),
            static_cast<std::streamsize>(byte_count)
        );
        if (!in || static_cast<std::size_t>(in.gcount()) != byte_count)
            throw std::runtime_error("Truncated PPM pixel payload: " + path.string());

        return img;
    }

    void save_ppm(const std::filesystem::path& path, const RgbImage& image)
    {
        if (image.width == 0 || image.height == 0 ||
            image.width > std::numeric_limits<std::size_t>::max() / image.height / 3 ||
            image.pixels.size() != image.width * image.height * 3)
        {
            throw std::runtime_error("Invalid RgbImage dimensions for PPM export");
        }

        std::ofstream out(path, std::ios::binary);
        if (!out)
            throw std::runtime_error("Cannot create PPM file: " + path.string());

        const std::string header =
            "P6\n" +
            std::to_string(image.width) + " " + std::to_string(image.height) +
            "\n255\n";

        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        out.write(
            reinterpret_cast<const char*>(image.pixels.data()),
            static_cast<std::streamsize>(image.pixels.size())
        );
        if (!out)
            throw std::runtime_error("Failed writing PPM file: " + path.string());
    }
}
