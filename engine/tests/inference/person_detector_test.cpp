#include "inference/image_io.hpp"
#include "inference/person_detector.hpp"
#include "sam3d/file_integrity.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    void write_varint(std::vector<std::uint8_t>& buf, std::uint64_t v)
    {
        while (v >= 0x80u)
        {
            buf.push_back(static_cast<std::uint8_t>((v & 0x7Fu) | 0x80u));
            v >>= 7;
        }
        buf.push_back(static_cast<std::uint8_t>(v));
    }

    void write_tag(std::vector<std::uint8_t>& buf, std::uint32_t field, std::uint32_t wire)
    {
        write_varint(buf, (static_cast<std::uint64_t>(field) << 3) | wire);
    }

    void write_bytes_field(
        std::vector<std::uint8_t>& buf,
        std::uint32_t field,
        const std::vector<std::uint8_t>& bytes
    )
    {
        write_tag(buf, field, 2);
        write_varint(buf, bytes.size());
        buf.insert(buf.end(), bytes.begin(), bytes.end());
    }

    void write_str_field(
        std::vector<std::uint8_t>& buf,
        std::uint32_t field,
        const std::string& s
    )
    {
        write_tag(buf, field, 2);
        write_varint(buf, s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }

    std::vector<std::uint8_t> make_vi(const std::string& name, const std::vector<int64_t>& dims)
    {
        std::vector<std::uint8_t> shape;
        for (const int64_t d : dims)
        {
            std::vector<std::uint8_t> dim;
            write_tag(dim, 1, 0);
            write_varint(dim, static_cast<std::uint64_t>(d));
            write_bytes_field(shape, 1, dim);
        }
        std::vector<std::uint8_t> tt;
        write_tag(tt, 1, 0);
        write_varint(tt, 1);  // FLOAT
        write_bytes_field(tt, 2, shape);
        std::vector<std::uint8_t> tp;
        write_bytes_field(tp, 1, tt);
        std::vector<std::uint8_t> vi;
        write_str_field(vi, 1, name);
        write_bytes_field(vi, 2, tp);
        return vi;
    }

    void write_dummy_yolox(
        const std::filesystem::path& path,
        const std::vector<float>& raw_output
    )
    {
        std::vector<std::uint8_t> raw_bytes(raw_output.size() * sizeof(float));
        std::memcpy(raw_bytes.data(), raw_output.data(), raw_bytes.size());

        std::vector<std::uint8_t> tensor;
        for (const int64_t d : {1, 8400, 85})
        {
            write_tag(tensor, 1, 0);
            write_varint(tensor, static_cast<std::uint64_t>(d));
        }
        write_tag(tensor, 2, 0);
        write_varint(tensor, 1);  // FLOAT
        write_bytes_field(tensor, 9, raw_bytes);

        std::vector<std::uint8_t> attr;
        write_str_field(attr, 1, "value");
        write_bytes_field(attr, 5, tensor);
        write_tag(attr, 20, 0);
        write_varint(attr, 4);

        std::vector<std::uint8_t> node;
        write_str_field(node, 2, "output");
        write_str_field(node, 4, "Constant");
        write_bytes_field(node, 5, attr);

        std::vector<std::uint8_t> graph;
        write_bytes_field(graph, 1, node);
        write_str_field(graph, 2, "dummy_yolox");
        write_bytes_field(graph, 11, make_vi("images", {1, 3, 640, 640}));
        write_bytes_field(graph, 12, make_vi("output", {1, 8400, 85}));

        std::vector<std::uint8_t> opset;
        write_tag(opset, 2, 0);
        write_varint(opset, 17);

        std::vector<std::uint8_t> model;
        write_tag(model, 1, 0);
        write_varint(model, 9);
        write_bytes_field(model, 7, graph);
        write_bytes_field(model, 8, opset);

        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(model.size()));
    }

    void expect_close(float a, float b, float tol, const char* label)
    {
        if (std::abs(a - b) > tol)
        {
            throw std::runtime_error(
                std::string(label) + ": expected " + std::to_string(b) +
                ", got " + std::to_string(a)
            );
        }
    }
}

int main(int argc, char** argv)
{
    if (argc == 3)
    {
        try
        {
            const auto img = inference::load_image(argv[2]);
            auto det = inference::PersonDetector::load_from_manifest(argv[1]);
            const auto boxes = det.detect(img.pixels, img.height, img.width);
            std::cout << "Detected " << boxes.size() << " person(s) on "
                      << img.width << "x" << img.height << std::endl;
            for (std::size_t i = 0; i < boxes.size(); ++i)
            {
                std::cout << "  [" << i << "] score=" << boxes[i].score
                          << " bbox=[" << boxes[i].x1 << ", " << boxes[i].y1
                          << ", " << boxes[i].x2 << ", " << boxes[i].y2 << "]" << std::endl;
            }
            return 0;
        }
        catch (const std::exception& e)
        {
            std::cerr << "Detector run failed: " << e.what() << std::endl;
            return 1;
        }
    }

    const auto tmp = std::filesystem::temp_directory_path() / "sam3d_blender_yolox_test.onnx";
    try
    {
        std::vector<float> raw(
            inference::kYoloxAnchorCount * inference::kYoloxStrideWidth, 0.0f
        );

        const std::size_t a1 = 20 * 80 + 10;
        raw[a1 * 85 + 0] = 0.0f;
        raw[a1 * 85 + 1] = 0.0f;
        raw[a1 * 85 + 2] = std::log(10.0f);
        raw[a1 * 85 + 3] = std::log(20.0f);
        raw[a1 * 85 + 4] = 0.9f;
        raw[a1 * 85 + 5] = 0.9f;

        const std::size_t a2 = 20 * 80 + 11;
        raw[a2 * 85 + 0] = 0.0f;
        raw[a2 * 85 + 1] = 0.0f;
        raw[a2 * 85 + 2] = std::log(10.0f);
        raw[a2 * 85 + 3] = std::log(20.0f);
        raw[a2 * 85 + 4] = 0.8f;
        raw[a2 * 85 + 5] = 0.8f;

        const std::size_t a3 = 6400 + 20 * 40 + 30;
        raw[a3 * 85 + 0] = 0.0f;
        raw[a3 * 85 + 1] = 0.0f;
        raw[a3 * 85 + 2] = std::log(4.0f);
        raw[a3 * 85 + 3] = std::log(8.0f);
        raw[a3 * 85 + 4] = 0.8f;
        raw[a3 * 85 + 5] = 0.7f;

        const std::size_t a4 = 6400 + 5 * 40 + 5;
        raw[a4 * 85 + 2] = std::log(4.0f);
        raw[a4 * 85 + 3] = std::log(4.0f);
        raw[a4 * 85 + 4] = 0.99f;
        raw[a4 * 85 + 6] = 0.99f;

        const auto boxes = inference::decode_yolox_person_boxes(
            raw, 0.5f, 1280, 720, 0.35f, 0.45f, 16, 0
        );
        if (boxes.size() != 2)
            throw std::runtime_error("Expected 2 decoded person boxes after NMS");
        expect_close(boxes[0].x1, 80.0f, 1e-3f, "box0 x1");
        expect_close(boxes[0].y1, 160.0f, 1e-3f, "box0 y1");
        expect_close(boxes[0].x2, 240.0f, 1e-3f, "box0 x2");
        expect_close(boxes[0].y2, 480.0f, 1e-3f, "box0 y2");
        expect_close(boxes[1].x1, 896.0f, 1e-3f, "box1 x1");
        expect_close(boxes[1].y1, 512.0f, 1e-3f, "box1 y1");

        write_dummy_yolox(tmp, raw);
        inference::DetectorConfig cfg;
        cfg.expected_bytes = std::filesystem::file_size(tmp);
        cfg.expected_sha256 = sam3d::sha256_file(tmp);
        auto det = inference::PersonDetector::load(tmp, cfg);
        std::vector<std::uint8_t> img(720 * 1280 * 3, 128);
        const auto ort_boxes = det.detect(img, 720, 1280);
        if (ort_boxes.size() != 2)
            throw std::runtime_error("Expected 2 boxes from ORT dummy detector");

        std::filesystem::remove(tmp);
        std::cout << "PersonDetector tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::filesystem::remove(tmp);
        std::cerr << "PersonDetector test failed: " << error.what() << std::endl;
        return 1;
    }
}
