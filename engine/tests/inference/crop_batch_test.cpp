#include "inference/crop_batch.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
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

int main()
{
    try
    {
        // 1. IEEE-754 fp16 sanity checks
        if (inference::float_to_fp16(0.0f) != 0x0000u ||
            inference::float_to_fp16(-0.0f) != 0x8000u ||
            inference::float_to_fp16(1.0f) != 0x3C00u ||
            inference::float_to_fp16(-2.0f) != 0xC000u ||
            inference::float_to_fp16(0.5f) != 0x3800u)
        {
            throw std::runtime_error("float_to_fp16 bit pattern mismatch");
        }

        // 2. Uniform RGB image (100x200) + centered box [25, 0, 175, 100]
        const std::size_t h = 100;
        const std::size_t w = 200;
        std::vector<std::uint8_t> image(h * w * 3);
        for (std::size_t i = 0; i < h * w; ++i)
        {
            image[i * 3 + 0] = 255;
            image[i * 3 + 1] = 0;
            image[i * 3 + 2] = 128;
        }

        const std::vector<float> box{25.0f, 0.0f, 175.0f, 100.0f};
        const auto batch = inference::prepare_crop_batch(image, h, w, box, 1.25f);

        expect_close(batch.bbox_center[0], 100.0f, 1e-4f, "bbox_center x");
        expect_close(batch.bbox_center[1], 50.0f, 1e-4f, "bbox_center y");
        expect_close(batch.bbox_scale[0], 250.0f, 1e-4f, "bbox_scale");

        const std::size_t plane512 = inference::kImageSize * inference::kImageSize;
        if (batch.images.size() != 3 * plane512)
            throw std::runtime_error("Unexpected CropBatch image size");

        const std::size_t center_idx = 256 * inference::kImageSize + 256;
        expect_close(batch.images[0 * plane512 + center_idx], 1.0f, 1e-4f, "center R");
        expect_close(batch.images[1 * plane512 + center_idx], 0.0f, 1e-4f, "center G");
        expect_close(batch.images[2 * plane512 + center_idx], 128.0f / 255.0f, 1e-4f, "center B");

        // 3. backbone_input dimensions and trimmed center pixel check
        const auto bb_in = inference::backbone_input(batch);
        const std::size_t plane384 = inference::kImageSize * inference::kBackboneWidth;
        if (bb_in.size() != 3 * plane384)
            throw std::runtime_error("Unexpected backbone_input size");

        const std::size_t bb_center = 256 * inference::kBackboneWidth + (256 - inference::kBackboneTrim);
        if (bb_in[0 * plane384 + bb_center] != inference::float_to_fp16((1.0f - 0.485f) / 0.229f))
            throw std::runtime_error("backbone_input fp16 center mismatch");

        // 4. ray_condition and decoder_condition shapes + center ray == 0
        const auto rays = inference::ray_condition(batch);
        if (rays.size() != 2 * plane384)
            throw std::runtime_error("Unexpected ray_condition size");
        expect_close(rays[0 * plane384 + bb_center], 0.0f, 1e-5f, "center ray x");
        expect_close(rays[1 * plane384 + bb_center], 0.0f, 1e-5f, "center ray y");

        const auto cond = inference::decoder_condition(batch);
        if (cond.size() != 3)
            throw std::runtime_error("Unexpected decoder_condition size");
        expect_close(cond[0], 0.0f, 1e-5f, "cond x");
        expect_close(cond[1], 0.0f, 1e-5f, "cond y");
        const float expected_focal = std::sqrt(100.0f * 100.0f + 200.0f * 200.0f);
        expect_close(cond[2], 250.0f / expected_focal, 1e-5f, "cond scale");

        // 5. project_camera
        const std::vector<float> pred_cam{-0.5f, 0.0f, 0.0f};
        const std::vector<float> kp3d{0.0f, 0.0f, 0.0f};
        const auto proj = inference::project_camera(pred_cam, kp3d, 1, batch, 1.0f);
        const float expected_depth = 2.0f * expected_focal / (250.0f * 0.5f + 1e-8f);
        expect_close(proj.pred_cam_t[2], expected_depth, 1e-3f, "cam_t z");
        expect_close(proj.pred_keypoints_2d[0], 100.0f, 1e-4f, "kp2d x");
        expect_close(proj.pred_keypoints_2d[1], 50.0f, 1e-4f, "kp2d y");
        expect_close(proj.pred_keypoints_2d_cropped[0], 0.0f, 1e-5f, "kp2d crop x");
        expect_close(proj.pred_keypoints_2d_cropped[1], 0.0f, 1e-5f, "kp2d crop y");

        // 6. hand_boxes_from_tokens
        const std::vector<float> norm_hand_boxes{
            0.5f, 0.5f, 0.2f, 0.4f,
            0.25f, 0.75f, 0.1f, 0.1f
        };
        const auto hboxes = inference::hand_boxes_from_tokens(norm_hand_boxes, batch);
        expect_close(hboxes.left_xyxy[0], 50.0f, 1e-4f, "left_xyxy[0]");
        expect_close(hboxes.left_xyxy[1], 0.0f, 1e-4f, "left_xyxy[1]");
        expect_close(hboxes.left_xyxy[2], 150.0f, 1e-4f, "left_xyxy[2]");
        expect_close(hboxes.left_xyxy[3], 100.0f, 1e-4f, "left_xyxy[3]");
        expect_close(hboxes.right_xyxy[0], 25.0f, 1e-4f, "right_xyxy[0]");
        expect_close(hboxes.right_xyxy[1], 100.0f, 1e-4f, "right_xyxy[1]");
        expect_close(hboxes.right_xyxy[2], 50.0f, 1e-4f, "right_xyxy[2]");
        expect_close(hboxes.right_xyxy[3], 125.0f, 1e-4f, "right_xyxy[3]");

        // 7. flip_rgb_horizontal
        const std::vector<std::uint8_t> small_img{
            1, 2, 3,   4, 5, 6,   7, 8, 9,
            10, 11, 12,  13, 14, 15,  16, 17, 18
        };
        const auto flipped = inference::flip_rgb_horizontal(small_img, 2, 3);
        if (flipped != std::vector<std::uint8_t>{
                7, 8, 9,   4, 5, 6,   1, 2, 3,
                16, 17, 18,  13, 14, 15,  10, 11, 12})
        {
            throw std::runtime_error("flip_rgb_horizontal mismatch");
        }

        std::cout << "CropBatch tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "CropBatch test failed: " << error.what() << std::endl;
        return 1;
    }
}
