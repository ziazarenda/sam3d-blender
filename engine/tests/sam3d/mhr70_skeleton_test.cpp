#include "sam3d/mhr70_skeleton.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
    void require(bool condition, const std::string& message)
    {
        if (!condition)
            throw std::runtime_error(message);
    }

    void require_near(float actual, float expected, float tolerance, const std::string& what)
    {
        if (std::fabs(actual - expected) > tolerance)
        {
            throw std::runtime_error(
                what + ": expected " + std::to_string(expected) + " +/- " +
                std::to_string(tolerance) + ", got " + std::to_string(actual)
            );
        }
    }

    // One batch, one keypoint under test, everything else padded.
    struct Scenario
    {
        std::size_t image_width = 640;
        std::size_t image_height = 480;
        std::vector<float> bbox = {100.0f, 50.0f, 500.0f, 450.0f};
        std::vector<float> scores = {1.0f};
        float x = 300.0f;
        float y = 200.0f;
        float z3 = 0.0f;    // keypoint z in the model's canonical space
        float cam_z = 5.0f; // camera distance, so depth = z3 + cam_z

        float run(std::size_t keypoint = 0) const
        {
            constexpr std::size_t k = sam3d::kMhrKeypointCount;
            std::vector<float> kp3(k * 3, 0.0f);
            std::vector<float> kp2(k * 2, 0.0f);
            std::vector<float> cam_t = {0.0f, 0.0f, cam_z};

            kp3[keypoint * 3 + 2] = z3;
            kp2[keypoint * 2 + 0] = x;
            kp2[keypoint * 2 + 1] = y;

            sam3d::Mhr70ConfidenceInput in;
            in.keypoints_3d = kp3;
            in.keypoints_2d = kp2;
            in.cam_t = cam_t;
            in.bboxes = bbox;
            in.det_scores = scores;
            in.batch_size = 1;
            in.image_width = image_width;
            in.image_height = image_height;

            const auto confidence = sam3d::mhr70_keypoint_confidence(in);
            require(confidence.size() == k, "confidence must be [1, 70]");
            return confidence[keypoint];
        }
    };

    void test_metadata()
    {
        require(
            sam3d::kMhr70KeypointNames.size() == sam3d::kMhrKeypointCount,
            "there must be 70 keypoint names"
        );
        require(sam3d::kMhr70SkeletonPairs.size() == 65, "there must be 65 skeleton links");

        // Spot checks against the upstream mhr70.py tables.
        require(std::string(sam3d::kMhr70KeypointNames[0]) == "nose", "kp0 must be nose");
        require(std::string(sam3d::kMhr70KeypointNames[5]) == "left_shoulder", "kp5");
        require(std::string(sam3d::kMhr70KeypointNames[6]) == "right_shoulder", "kp6");
        require(std::string(sam3d::kMhr70KeypointNames[41]) == "right_wrist", "kp41");
        require(std::string(sam3d::kMhr70KeypointNames[62]) == "left_wrist", "kp62");
        require(std::string(sam3d::kMhr70KeypointNames[69]) == "neck", "kp69");

        std::set<std::pair<int, int>> seen;
        for (const auto& pair : sam3d::kMhr70SkeletonPairs)
        {
            const int a = static_cast<int>(pair[0]);
            const int b = static_cast<int>(pair[1]);
            require(
                a < static_cast<int>(sam3d::kMhrKeypointCount) &&
                    b < static_cast<int>(sam3d::kMhrKeypointCount),
                "link endpoint out of range"
            );
            require(a != b, "a link must connect two different keypoints");
            const auto key = std::minmax(a, b);
            require(seen.insert(key).second, "duplicate skeleton link");
        }

        auto find_pair = [](int a, int b) {
            for (const auto& pair : sam3d::kMhr70SkeletonPairs)
                if ((pair[0] == a && pair[1] == b) || (pair[0] == b && pair[1] == a))
                    return true;
            return false;
        };
        require(find_pair(5, 6), "the shoulder line must be linked");
        require(find_pair(9, 10), "the hips must be linked");
        require(find_pair(7, 62), "left elbow must reach the left wrist");
        require(find_pair(8, 41), "right elbow must reach the right wrist");
        require(find_pair(13, 11), "left ankle must reach the left knee");
        require(find_pair(62, 45), "left wrist must reach the left thumb");
        require(find_pair(41, 40), "right wrist must reach the right pinky third joint");
        require(!find_pair(69, 67), "auxiliary keypoints carry no upstream link");
    }

    void test_confidence()
    {
        // A keypoint centred inside the box and the image keeps only the
        // detector score.
        Scenario centred;
        require_near(centred.run(), 1.0f, 1e-6f, "centred keypoint at score 1");

        Scenario scored;
        scored.scores = {0.8f};
        require_near(scored.run(), 0.8f, 1e-6f, "centred keypoint at score 0.8");

        // Behind the camera is zero no matter where it projects.
        Scenario behind;
        behind.z3 = -10.0f;
        behind.x = 300.0f;
        require(behind.run() == 0.0f, "a keypoint behind the camera must be 0");

        // Far outside the image is zero.
        Scenario offscreen;
        offscreen.x = -500.0f;
        require(offscreen.run() == 0.0f, "a keypoint far offscreen must be 0");

        // Just outside the image fades instead of blinking out.
        Scenario edge;
        edge.x = 640.0f + 12.0f;  // image margin is 5% of 480 = 24 px
        const float edge_conf = edge.run();
        require(edge_conf > 0.0f && edge_conf < 1.0f, "the image edge must fade, not cut");

        // Just outside the box fades over the box margin.
        Scenario outside_box;
        outside_box.x = 520.0f;  // 20 px past the box's right edge
        const float box_conf = outside_box.run();
        require(box_conf > 0.0f && box_conf < 1.0f, "the box edge must fade, not cut");
        require(box_conf < centred.run(), "straying past the box must lower confidence");

        // The detector score scales the whole thing.
        Scenario low_score;
        low_score.scores = {0.5f};
        require_near(low_score.run(), 0.5f * centred.run(), 1e-6f, "score scaling");

        // A second batch is independent of the first.
        Scenario batch;
        batch.scores = {1.0f, 0.4f};
        constexpr std::size_t k = sam3d::kMhrKeypointCount;
        std::vector<float> kp3(k * 6, 0.0f);
        std::vector<float> kp2(k * 4, 0.0f);
        std::vector<float> cam_t = {0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 5.0f};
        std::vector<float> bboxes = {
            100.0f, 50.0f, 500.0f, 450.0f,
            100.0f, 50.0f, 500.0f, 450.0f};
        for (std::size_t b = 0; b < 2; ++b)
        {
            kp2[(b * k + 0) * 2 + 0] = 300.0f;
            kp2[(b * k + 0) * 2 + 1] = 200.0f;
        }

        sam3d::Mhr70ConfidenceInput in;
        in.keypoints_3d = kp3;
        in.keypoints_2d = kp2;
        in.cam_t = cam_t;
        in.bboxes = bboxes;
        const std::vector<float> scores = {1.0f, 0.4f};
        in.det_scores = scores;
        in.batch_size = 2;
        in.image_width = 640;
        in.image_height = 480;

        const auto two = sam3d::mhr70_keypoint_confidence(in);
        require(two.size() == 2 * k, "confidence must be [2, 70]");
        require_near(two[0], 1.0f, 1e-6f, "batch 0 score");
        require_near(two[k], 0.4f, 1e-6f, "batch 1 score");

        // Missing boxes and scores fall back to "whole image, fully certain".
        in.bboxes = {};
        in.det_scores = {};
        const auto bare = sam3d::mhr70_keypoint_confidence(in);
        require_near(bare[0], 1.0f, 1e-6f, "no box, no score");
        require_near(bare[k], 1.0f, 1e-6f, "no box, no score (batch 1)");

        // Degenerate input is rejected loudly.
        in.image_width = 0;
        bool threw = false;
        try
        {
            sam3d::mhr70_keypoint_confidence(in);
        }
        catch (const std::runtime_error&)
        {
            threw = true;
        }
        require(threw, "a zero image size must throw");
    }
}

int main()
{
    try
    {
        test_metadata();
        test_confidence();
        std::cout << "MHR-70 skeleton tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "MHR-70 skeleton test failed: " << e.what() << std::endl;
        return 1;
    }
}
