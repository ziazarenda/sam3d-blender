#include "face/face_constants.hpp"
#include "face/face_detector.hpp"
#include "face/face_resample.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
    void expect_close(float actual, float expected, float tolerance, const char* what)
    {
        if (!(std::fabs(actual - expected) <= tolerance))
        {
            throw std::runtime_error(
                std::string(what) + ": expected " + std::to_string(expected) +
                " +/- " + std::to_string(tolerance) + " but got " + std::to_string(actual)
            );
        }
    }

    void test_ssd_anchors()
    {
        const std::array<int, 4> strides{8, 16, 16, 16};
        const auto anchors = face::generate_ssd_anchors(128, strides);

        // MediaPipe's BlazeFace short-range model emits 896 anchors:
        // 16x16 cells with 2 scales plus 8x8 cells with 6 scales.
        if (anchors.size() != 896)
            throw std::runtime_error("Expected 896 SSD anchors, got " + std::to_string(anchors.size()));

        // First anchor of the stride-8 layer.
        expect_close(anchors[0].x, 0.5f / 16.0f, 1e-6f, "anchor 0 x");
        expect_close(anchors[0].y, 0.5f / 16.0f, 1e-6f, "anchor 0 y");

        // Second cell in x.
        expect_close(anchors[2].x, 1.5f / 16.0f, 1e-6f, "anchor 2 x");
        expect_close(anchors[2].y, 0.5f / 16.0f, 1e-6f, "anchor 2 y");

        // First anchor of the stride-16 layer (index 512).
        expect_close(anchors[512].x, 0.5f / 8.0f, 1e-6f, "anchor 512 x");
        expect_close(anchors[512].y, 0.5f / 8.0f, 1e-6f, "anchor 512 y");

        // Last anchor of the stride-16 layer.
        expect_close(anchors[895].x, 7.5f / 8.0f, 1e-6f, "anchor 895 x");
        expect_close(anchors[895].y, 7.5f / 8.0f, 1e-6f, "anchor 895 y");
    }

    void test_letterbox()
    {
        // A 4x2 image: the first row is red, green, blue, white and the
        // second row is black, white, red, green.
        std::vector<std::uint8_t> src{
            255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255,
            0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 255, 0};

        face::LetterboxPadding padding;
        const auto out = face::letterbox_square(src, 2, 4, 8, padding);

        if (out.size() != 8 * 8 * 3)
            throw std::runtime_error("Letterbox produced the wrong size");

        // The 4x2 image is scaled by 2 into an 8x8 square, so it occupies the
        // full width and 4 rows in the middle; the top and bottom borders
        // are one quarter of the square each.
        expect_close(padding.left, 0.0f, 1e-6f, "letterbox left");
        expect_close(padding.top, 0.25f, 1e-6f, "letterbox top");
        expect_close(padding.width_scale, 1.0f, 1e-6f, "letterbox width scale");
        expect_close(padding.height_scale, 0.5f, 1e-6f, "letterbox height scale");

        // Row 2 is the first row of the content: red, green, blue, white.
        const std::size_t red = (2 * 8 + 0) * 3;
        if (out[red] != 255 || out[red + 1] != 0 || out[red + 2] != 0)
            throw std::runtime_error("Letterbox did not preserve the red pixel");

        // The content is scaled by 2, so source columns map to dst columns
        // 0-1 (red), 2-3 (green), 4-5 (blue) and 6-7 (white).
        const std::size_t green = (2 * 8 + 2) * 3;
        if (out[green] != 0 || out[green + 1] != 255 || out[green + 2] != 0)
            throw std::runtime_error("Letterbox did not preserve the green pixel");

        // Row 0 lies in the border and must be black.
        if (out[0] != 0 || out[1] != 0 || out[2] != 0)
            throw std::runtime_error("Letterbox border is not zero");

        // Row 5 is the second row of the content: black, white, red, green.
        const std::size_t red2 = (4 * 8 + 4) * 3;
        if (out[red2] != 255 || out[red2 + 1] != 0 || out[red2 + 2] != 0)
            throw std::runtime_error("Letterbox did not preserve the second red pixel");

        // Unletterboxing maps the square back onto the source image.
        float x = 0.5f;
        float y = 0.25f;
        face::unletterbox_point(padding, x, y);
        expect_close(x, 0.5f, 1e-6f, "unletterbox x");
        expect_close(y, 0.0f, 1e-6f, "unletterbox y");
    }

    void test_decode_detections()
    {
        const std::array<int, 4> strides{8, 16, 16, 16};
        const auto anchors = face::generate_ssd_anchors(128, strides);

        std::vector<float> regressors(anchors.size() * 16, 0.0f);
        std::vector<float> classifiers(anchors.size(), -10.0f);

        // Anchor 0: a box centred on the anchor with a 64x64 size and two
        // keypoints.  The score logit is chosen so that sigmoid(score) > 0.5.
        const auto& anchor = anchors[0];
        regressors[0] = 0.0f;                                  // dx
        regressors[1] = 0.0f;                                  // dy
        regressors[2] = 64.0f;                                 // width
        regressors[3] = 64.0f;                                 // height
        regressors[4] = -10.0f;                                // kp0 x
        regressors[5] = -10.0f;                                // kp0 y
        regressors[6] = 10.0f;                                 // kp1 x
        regressors[7] = 10.0f;                                 // kp1 y
        classifiers[0] = 2.0f;

        face::LetterboxPadding padding;  // identity letterbox
        padding.left = 0.0f;
        padding.top = 0.0f;
        padding.width_scale = 1.0f;
        padding.height_scale = 1.0f;

        const auto detections = face::decode_face_detections(
            regressors, classifiers, anchors, 128.0f, padding, 0.5f, 0.3f
        );

        if (detections.size() != 1)
            throw std::runtime_error("Expected exactly one decoded detection");

        const auto& det = detections[0];
        expect_close(det.score, 1.0f / (1.0f + std::exp(-2.0f)), 1e-5f, "detection score");
        expect_close(det.x, anchor.x - 0.25f, 1e-5f, "detection x");
        expect_close(det.y, anchor.y - 0.25f, 1e-5f, "detection y");
        expect_close(det.width, 0.5f, 1e-5f, "detection width");
        expect_close(det.height, 0.5f, 1e-5f, "detection height");
        expect_close(det.keypoint_x[0], anchor.x - 10.0f / 128.0f, 1e-5f, "kp0 x");
        expect_close(det.keypoint_y[1], anchor.y + 10.0f / 128.0f, 1e-5f, "kp1 y");
    }

    void test_constants()
    {
        if (face::kBlendshapeLandmarkSubset.size() != 146)
            throw std::runtime_error("Expected 146 blendshape landmarks");
        if (face::kBlendshapeNames.size() != 52)
            throw std::runtime_error("Expected 52 blendshape names");
        if (std::string(face::kBlendshapeNames[0]) != "_neutral")
            throw std::runtime_error("Unexpected first blendshape name");
        if (std::string(face::kBlendshapeNames[25]) != "jawOpen")
            throw std::runtime_error("Unexpected jawOpen blendshape index");
        if (std::string(face::kBlendshapeNames[51]) != "noseSneerRight")
            throw std::runtime_error("Unexpected last blendshape name");

        // Every subset index must address one of the 478 face landmarks.
        for (const int index : face::kBlendshapeLandmarkSubset)
        {
            if (index < 0 || index >= static_cast<int>(face::kFaceLandmarkCount))
                throw std::runtime_error("Blendshape landmark index out of range");
        }
    }
}

int main()
{
    try
    {
        test_ssd_anchors();
        test_letterbox();
        test_decode_detections();
        test_constants();
        std::cout << "FaceDetector tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FaceDetector test failed: " << error.what() << std::endl;
        return 1;
    }
}
