#pragma once

// MHR-70 keypoint metadata and the confidence heuristic that annotates an
// infer result for the Blender skeleton overlay.
//
// The model has no confidence tensor: the per-keypoint signals available
// after decoding are only the projected 2D position, its camera-space depth
// and the detector box the pose was inferred from.  `mhr70_keypoint_confidence`
// combines them into one number in [0, 1] per keypoint:
//
//   confidence = detection_score * in_front_of_camera * inside_image * near_bbox
//
// The geometric factors fall off linearly over a margin instead of cutting
// off at the exact border, so a joint half out of frame fades rather than
// blinks, and a limb that strays past the detector box stays visible while
// it is close.

#include "sam3d/mhr_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace sam3d
{
    // Keypoint names, indexed like `pred_keypoints_*`.  Taken from the
    // upstream `original_keypoint_info` table of facebookresearch/sam-3d-body
    // (sam_3d_body/metadata/mhr70.py, MIT-referenced code alongside the
    // model's own license).
    inline constexpr std::array<const char*, kMhrKeypointCount> kMhr70KeypointNames = {
        "nose",
        "left_eye",
        "right_eye",
        "left_ear",
        "right_ear",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
        "left_big_toe_tip",
        "left_small_toe_tip",
        "left_heel",
        "right_big_toe_tip",
        "right_small_toe_tip",
        "right_heel",
        "right_thumb_tip",
        "right_thumb_first_joint",
        "right_thumb_second_joint",
        "right_thumb_third_joint",
        "right_index_tip",
        "right_index_first_joint",
        "right_index_second_joint",
        "right_index_third_joint",
        "right_middle_tip",
        "right_middle_first_joint",
        "right_middle_second_joint",
        "right_middle_third_joint",
        "right_ring_tip",
        "right_ring_first_joint",
        "right_ring_second_joint",
        "right_ring_third_joint",
        "right_pinky_tip",
        "right_pinky_first_joint",
        "right_pinky_second_joint",
        "right_pinky_third_joint",
        "right_wrist",
        "left_thumb_tip",
        "left_thumb_first_joint",
        "left_thumb_second_joint",
        "left_thumb_third_joint",
        "left_index_tip",
        "left_index_first_joint",
        "left_index_second_joint",
        "left_index_third_joint",
        "left_middle_tip",
        "left_middle_first_joint",
        "left_middle_second_joint",
        "left_middle_third_joint",
        "left_ring_tip",
        "left_ring_first_joint",
        "left_ring_second_joint",
        "left_ring_third_joint",
        "left_pinky_tip",
        "left_pinky_first_joint",
        "left_pinky_second_joint",
        "left_pinky_third_joint",
        "left_wrist",
        "left_olecranon",
        "right_olecranon",
        "left_cubital_fossa",
        "right_cubital_fossa",
        "left_acromion",
        "right_acromion",
        "neck",
    };

    using Mhr70Pair = std::array<std::uint8_t, 2>;

    // The upstream `skeleton_info` links as index pairs into
    // kMhr70KeypointNames: 65 links covering the body, feet and all ten
    // fingers.  The seven auxiliary keypoints (neck, olecranon, cubital
    // fossa, acromion) are predicted but carry no upstream link; callers
    // that draw a display skeleton may add their own on top.
    inline constexpr std::array<Mhr70Pair, 65> kMhr70SkeletonPairs = {{
        {{13, 11}},  // left ankle - left knee
        {{11, 9}},   // left knee - left hip
        {{14, 12}},  // right ankle - right knee
        {{12, 10}},  // right knee - right hip
        {{9, 10}},   // hips
        {{5, 9}},    // left shoulder - left hip
        {{6, 10}},   // right shoulder - right hip
        {{5, 6}},    // shoulders
        {{5, 7}},    // left shoulder - left elbow
        {{6, 8}},    // right shoulder - right elbow
        {{7, 62}},   // left elbow - left wrist
        {{8, 41}},   // right elbow - right wrist
        {{1, 2}},    // eyes
        {{0, 1}},    // nose - left eye
        {{0, 2}},    // nose - right eye
        {{1, 3}},    // left eye - left ear
        {{2, 4}},    // right eye - right ear
        {{3, 5}},    // left ear - left shoulder
        {{4, 6}},    // right ear - right shoulder
        {{13, 15}},  // left ankle - left big toe
        {{13, 16}},  // left ankle - left small toe
        {{13, 17}},  // left ankle - left heel
        {{14, 18}},  // right ankle - right big toe
        {{14, 19}},  // right ankle - right small toe
        {{14, 20}},  // right ankle - right heel
        {{62, 45}},  // left wrist - left thumb third joint
        {{45, 44}},  // left thumb chain
        {{44, 43}},
        {{43, 42}},
        {{62, 49}},  // left wrist - left index third joint
        {{49, 48}},  // left index chain
        {{48, 47}},
        {{47, 46}},
        {{62, 53}},  // left wrist - left middle third joint
        {{53, 52}},  // left middle chain
        {{52, 51}},
        {{51, 50}},
        {{62, 57}},  // left wrist - left ring third joint
        {{57, 56}},  // left ring chain
        {{56, 55}},
        {{55, 54}},
        {{62, 61}},  // left wrist - left pinky third joint
        {{61, 60}},  // left pinky chain
        {{60, 59}},
        {{59, 58}},
        {{41, 24}},  // right wrist - right thumb third joint
        {{24, 23}},  // right thumb chain
        {{23, 22}},
        {{22, 21}},
        {{41, 28}},  // right wrist - right index third joint
        {{28, 27}},  // right index chain
        {{27, 26}},
        {{26, 25}},
        {{41, 32}},  // right wrist - right middle third joint
        {{32, 31}},  // right middle chain
        {{31, 30}},
        {{30, 29}},
        {{41, 36}},  // right wrist - right ring third joint
        {{36, 35}},  // right ring chain
        {{35, 34}},
        {{34, 33}},
        {{41, 40}},  // right wrist - right pinky third joint
        {{40, 39}},  // right pinky chain
        {{39, 38}},
        {{38, 37}},
    }};

    struct Mhr70ConfidenceInput
    {
        std::span<const float> keypoints_3d;  // [batch * 70 * 3]
        std::span<const float> keypoints_2d;  // [batch * 70 * 2]
        std::span<const float> cam_t;         // [batch * 3]
        std::span<const float> bboxes;        // [batch * 4] xyxy, optional
        std::span<const float> det_scores;    // [batch], optional
        std::size_t batch_size = 0;
        std::size_t image_width = 0;
        std::size_t image_height = 0;
    };

    // Per-keypoint confidence in [0, 1], row-major [batch * 70].  Zero for a
    // keypoint that is behind the camera, further than a margin outside the
    // image, or further than a margin outside its person's detector box.
    inline std::vector<float> mhr70_keypoint_confidence(const Mhr70ConfidenceInput& in)
    {
        constexpr std::size_t k = kMhrKeypointCount;
        std::vector<float> out(in.batch_size * k, 0.0f);

        if (in.batch_size == 0)
            return out;
        if (in.image_width == 0 || in.image_height == 0)
            throw std::runtime_error("mhr70_keypoint_confidence: image size is zero");
        if (in.keypoints_2d.size() < in.batch_size * k * 2 ||
            in.keypoints_3d.size() < in.batch_size * k * 3 ||
            in.cam_t.size() < in.batch_size * 3)
            throw std::runtime_error("mhr70_keypoint_confidence: input size mismatch");

        const float max_x = static_cast<float>(in.image_width - 1);
        const float max_y = static_cast<float>(in.image_height - 1);
        // Joints fade out over 5% of the short image edge (at least 8 px).
        const float image_margin = std::max(
            8.0f,
            0.05f * static_cast<float>(std::min(in.image_width, in.image_height))
        );

        for (std::size_t b = 0; b < in.batch_size; ++b)
        {
            const float* kp3 = in.keypoints_3d.data() + b * k * 3;
            const float* kp2 = in.keypoints_2d.data() + b * k * 2;
            const float cam_z = in.cam_t[b * 3 + 2];
            const float score =
                in.det_scores.size() > b ? std::clamp(in.det_scores[b], 0.0f, 1.0f) : 1.0f;

            const bool has_box = in.bboxes.size() >= (b + 1) * 4;
            const float bx1 = has_box ? in.bboxes[b * 4 + 0] : 0.0f;
            const float by1 = has_box ? in.bboxes[b * 4 + 1] : 0.0f;
            const float bx2 = has_box ? in.bboxes[b * 4 + 2] : max_x;
            const float by2 = has_box ? in.bboxes[b * 4 + 3] : max_y;
            // A limb may stray a third of the box diagonal past the box.
            const float box_margin = has_box
                ? std::max(8.0f, 0.30f * std::hypot(bx2 - bx1, by2 - by1))
                : 0.0f;

            for (std::size_t p = 0; p < k; ++p)
            {
                const float depth = kp3[p * 3 + 2] + cam_z;
                const float x = kp2[p * 2 + 0];
                const float y = kp2[p * 2 + 1];
                if (!(depth > 0.0f) || !std::isfinite(x) || !std::isfinite(y))
                    continue;  // stays 0

                const float out_x = std::max({0.0f - x, x - max_x, 0.0f});
                const float out_y = std::max({0.0f - y, y - max_y, 0.0f});
                const float image_out = std::hypot(out_x, out_y);
                if (image_out >= image_margin)
                    continue;

                float confidence = score * (1.0f - image_out / image_margin);

                if (has_box)
                {
                    const float box_out_x = std::max({bx1 - x, x - bx2, 0.0f});
                    const float box_out_y = std::max({by1 - y, y - by2, 0.0f});
                    const float box_out = std::hypot(box_out_x, box_out_y);
                    if (box_out >= box_margin)
                        continue;
                    confidence *= 1.0f - box_out / box_margin;
                }

                out[b * k + p] = std::clamp(confidence, 0.0f, 1.0f);
            }
        }
        return out;
    }
}
