#include "retargeting/default_rig/default_rig_retargeter.hpp"
#include "sam3d/mhr_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace retargeting::default_rig
{
    namespace
    {
        using Mat3 = std::array<float, 9>;
        using Quat = std::array<float, 4>;  // w, x, y, z

        constexpr int kMhrRoot = 1;
        constexpr int kMhrLUpleg = 2;
        constexpr int kMhrLLowleg = 3;
        constexpr int kMhrLFoot = 4;
        constexpr int kMhrLBall = 8;
        constexpr int kMhrRUpleg = 18;
        constexpr int kMhrRLowleg = 19;
        constexpr int kMhrRFoot = 20;
        constexpr int kMhrRBall = 24;
        constexpr int kMhrSpine0 = 34;
        constexpr int kMhrSpine1 = 35;
        constexpr int kMhrSpine2 = 36;
        constexpr int kMhrSpine3 = 37;
        constexpr int kMhrRClavicle = 38;
        constexpr int kMhrRUparm = 39;
        constexpr int kMhrRLowarm = 40;
        constexpr int kMhrRWrist = 42;
        constexpr int kMhrLClavicle = 74;
        constexpr int kMhrLUparm = 75;
        constexpr int kMhrLLowarm = 76;
        constexpr int kMhrLWrist = 78;
        constexpr int kMhrNeck = 110;
        constexpr int kMhrHead = 113;

        constexpr int kMhrRPinky0 = 43;
        constexpr int kMhrRPinky1 = 44;
        constexpr int kMhrRPinky2 = 45;
        constexpr int kMhrRPinky3 = 46;
        constexpr int kMhrRRing1 = 48;
        constexpr int kMhrRRing2 = 49;
        constexpr int kMhrRRing3 = 50;
        constexpr int kMhrRMiddle1 = 52;
        constexpr int kMhrRMiddle2 = 53;
        constexpr int kMhrRMiddle3 = 54;
        constexpr int kMhrRIndex1 = 56;
        constexpr int kMhrRIndex2 = 57;
        constexpr int kMhrRIndex3 = 58;
        constexpr int kMhrRThumb1 = 61;
        constexpr int kMhrRThumb2 = 62;
        constexpr int kMhrRThumb3 = 63;

        constexpr int kMhrLPinky0 = 79;
        constexpr int kMhrLPinky1 = 80;
        constexpr int kMhrLPinky2 = 81;
        constexpr int kMhrLPinky3 = 82;
        constexpr int kMhrLRing1 = 84;
        constexpr int kMhrLRing2 = 85;
        constexpr int kMhrLRing3 = 86;
        constexpr int kMhrLMiddle1 = 88;
        constexpr int kMhrLMiddle2 = 89;
        constexpr int kMhrLMiddle3 = 90;
        constexpr int kMhrLIndex1 = 92;
        constexpr int kMhrLIndex2 = 93;
        constexpr int kMhrLIndex3 = 94;
        constexpr int kMhrLThumb1 = 97;
        constexpr int kMhrLThumb2 = 98;
        constexpr int kMhrLThumb3 = 99;

        Mat3 mat3_mul(const Mat3& a, const Mat3& b) noexcept
        {
            Mat3 out{};
            for (std::size_t r = 0; r < 3; ++r)
            {
                for (std::size_t c = 0; c < 3; ++c)
                {
                    out[r * 3 + c] =
                        a[r * 3 + 0] * b[0 * 3 + c] +
                        a[r * 3 + 1] * b[1 * 3 + c] +
                        a[r * 3 + 2] * b[2 * 3 + c];
                }
            }
            return out;
        }

        Mat3 mat3_mul_transpose(const Mat3& a, const Mat3& b) noexcept
        {
            Mat3 out{};
            for (std::size_t r = 0; r < 3; ++r)
            {
                for (std::size_t c = 0; c < 3; ++c)
                {
                    out[r * 3 + c] =
                        a[r * 3 + 0] * b[c * 3 + 0] +
                        a[r * 3 + 1] * b[c * 3 + 1] +
                        a[r * 3 + 2] * b[c * 3 + 2];
                }
            }
            return out;
        }

        Mat3 mat3_transpose_mul(const Mat3& a, const Mat3& b) noexcept
        {
            Mat3 out{};
            for (std::size_t r = 0; r < 3; ++r)
            {
                for (std::size_t c = 0; c < 3; ++c)
                {
                    out[r * 3 + c] =
                        a[0 * 3 + r] * b[0 * 3 + c] +
                        a[1 * 3 + r] * b[1 * 3 + c] +
                        a[2 * 3 + r] * b[2 * 3 + c];
                }
            }
            return out;
        }

        Quat normalize_quat(const Quat& q) noexcept
        {
            const float n = std::sqrt(
                q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]
            );
            if (n <= 1e-12f)
                return {1.0f, 0.0f, 0.0f, 0.0f};
            const float inv = 1.0f / n;
            return {q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv};
        }

        Quat mat3_to_quat_wxyz(const Mat3& m) noexcept
        {
            const float trace = m[0] + m[4] + m[8];
            Quat q{};
            if (trace > 0.0f)
            {
                const float s = std::sqrt(trace + 1.0f) * 2.0f;
                q[0] = 0.25f * s;
                q[1] = (m[7] - m[5]) / s;
                q[2] = (m[2] - m[6]) / s;
                q[3] = (m[3] - m[1]) / s;
            }
            else if (m[0] > m[4] && m[0] > m[8])
            {
                const float s = std::sqrt(1.0f + m[0] - m[4] - m[8]) * 2.0f;
                q[0] = (m[7] - m[5]) / s;
                q[1] = 0.25f * s;
                q[2] = (m[1] + m[3]) / s;
                q[3] = (m[2] + m[6]) / s;
            }
            else if (m[4] > m[8])
            {
                const float s = std::sqrt(1.0f + m[4] - m[0] - m[8]) * 2.0f;
                q[0] = (m[2] - m[6]) / s;
                q[1] = (m[1] + m[3]) / s;
                q[2] = 0.25f * s;
                q[3] = (m[5] + m[7]) / s;
            }
            else
            {
                const float s = std::sqrt(1.0f + m[8] - m[0] - m[4]) * 2.0f;
                q[0] = (m[3] - m[1]) / s;
                q[1] = (m[2] + m[6]) / s;
                q[2] = (m[5] + m[7]) / s;
                q[3] = 0.25f * s;
            }
            return normalize_quat(q);
        }

        Mat3 quat_wxyz_to_mat3(const Quat& q_in) noexcept
        {
            const auto q = normalize_quat(q_in);
            const float w = q[0], x = q[1], y = q[2], z = q[3];
            return {
                1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - z * w),        2.0f * (x * z + y * w),
                2.0f * (x * y + z * w),        1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - x * w),
                2.0f * (x * z - y * w),        2.0f * (y * z + x * w),        1.0f - 2.0f * (x * x + y * y)
            };
        }

        Quat slerp_quat(const Quat& a_in, const Quat& b_in, float t) noexcept
        {
            const auto a = normalize_quat(a_in);
            auto b = normalize_quat(b_in);

            float dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
            if (dot < 0.0f)
            {
                dot = -dot;
                b = {-b[0], -b[1], -b[2], -b[3]};
            }

            if (dot > 0.9995f)
            {
                return normalize_quat({
                    a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1]),
                    a[2] + t * (b[2] - a[2]),
                    a[3] + t * (b[3] - a[3])
                });
            }

            const float theta0 = std::acos(std::clamp(dot, -1.0f, 1.0f));
            const float theta = theta0 * t;
            const float sin_theta = std::sin(theta);
            const float sin_theta0 = std::sin(theta0);
            const float s0 = std::cos(theta) - dot * sin_theta / sin_theta0;
            const float s1 = sin_theta / sin_theta0;

            return normalize_quat({
                s0 * a[0] + s1 * b[0],
                s0 * a[1] + s1 * b[1],
                s0 * a[2] + s1 * b[2],
                s0 * a[3] + s1 * b[3]
            });
        }

        constexpr Mat3 kMhrToSourceBasis{
            1.0f,  0.0f,  0.0f,
            0.0f,  0.0f, -1.0f,
            0.0f,  1.0f,  0.0f
        };

        Mat3 mhr_delta_to_source_world(
            std::span<const float> pred_global_rots,
            const sam3d::ModelManifest& manifest,
            int mhr_joint
        )
        {
            const auto it = manifest.neutral_rotations.find(mhr_joint);
            if (it == manifest.neutral_rotations.end())
            {
                throw std::runtime_error(
                    "Manifest is missing neutral_rotations for joint " +
                    std::to_string(mhr_joint)
                );
            }

            Mat3 pred{};
            const std::size_t off = static_cast<std::size_t>(mhr_joint) * 9;
            for (std::size_t i = 0; i < 9; ++i)
                pred[i] = pred_global_rots[off + i];

            const Mat3 delta_mhr = mat3_mul_transpose(pred, it->second);
            return mat3_mul_transpose(
                mat3_mul(kMhrToSourceBasis, delta_mhr),
                kMhrToSourceBasis
            );
        }

        Mat3 slerp_mat3(const Mat3& a, const Mat3& b, float t) noexcept
        {
            return quat_wxyz_to_mat3(
                slerp_quat(mat3_to_quat_wxyz(a), mat3_to_quat_wxyz(b), t)
            );
        }
    }

    std::vector<bool> compute_mhr_joint_visibility(
        std::span<const float> pred_joint_coords,
        const VisibilityOptions& options
    )
    {
        if (pred_joint_coords.size() != sam3d::kMhrJointCount * 3)
            throw std::runtime_error("pred_joint_coords must contain 127 * 3 floats");

        if (!options.check_visibility ||
            options.image_width == 0 ||
            options.image_height == 0 ||
            options.focal_length <= 0.0f)
        {
            return std::vector<bool>(sam3d::kMhrJointCount, true);
        }

        const float w = static_cast<float>(options.image_width);
        const float h = static_cast<float>(options.image_height);
        const float cx = w * 0.5f;
        const float cy = h * 0.5f;
        const float margin = options.margin_px;

        std::vector<bool> visible(sam3d::kMhrJointCount, false);
        for (std::size_t j = 0; j < sam3d::kMhrJointCount; ++j)
        {
            const float X = pred_joint_coords[j * 3 + 0] + options.pred_cam_t[0];
            const float Y = pred_joint_coords[j * 3 + 1] + options.pred_cam_t[1];
            const float Z = pred_joint_coords[j * 3 + 2] + options.pred_cam_t[2];
            if (Z <= 0.05f)
                continue;

            const float u = options.focal_length * (X / Z) + cx;
            const float v = options.focal_length * (Y / Z) + cy;
            visible[j] =
                (u >= -margin) && (u <= w + margin) &&
                (v >= -margin) && (v <= h + margin);
        }
        return visible;
    }

    DefaultPose retarget_mhr_to_default_rig(
        std::span<const float> pred_global_rots,
        std::span<const float> pred_joint_coords,
        const sam3d::ModelManifest& manifest,
        bool include_hands,
        const VisibilityOptions& visibility
    )
    {
        if (pred_global_rots.size() != sam3d::kMhrJointCount * 9)
            throw std::runtime_error("pred_global_rots must contain 127 * 9 floats");
        if (pred_joint_coords.size() != sam3d::kMhrJointCount * 3)
            throw std::runtime_error("pred_joint_coords must contain 127 * 3 floats");

        const auto joint_vis = compute_mhr_joint_visibility(pred_joint_coords, visibility);
        auto j_vis = [&](int j) -> bool
        {
            return joint_vis[static_cast<std::size_t>(j)];
        };

        auto src_world = [&](int j)
        {
            return mhr_delta_to_source_world(pred_global_rots, manifest, j);
        };

        const Mat3 r_root = src_world(kMhrRoot);
        const Mat3 r_sp0 = src_world(kMhrSpine0);
        const Mat3 r_sp1 = src_world(kMhrSpine1);
        const Mat3 r_sp2 = src_world(kMhrSpine2);
        const Mat3 r_sp3 = src_world(kMhrSpine3);
        const Mat3 r_neck = src_world(kMhrNeck);
        const Mat3 r_head = src_world(kMhrHead);

        const Mat3 r_lclav = src_world(kMhrLClavicle);
        const Mat3 r_luparm = src_world(kMhrLUparm);
        const Mat3 r_llowarm = src_world(kMhrLLowarm);
        const Mat3 r_lwrist = src_world(kMhrLWrist);

        const Mat3 r_rclav = src_world(kMhrRClavicle);
        const Mat3 r_ruparm = src_world(kMhrRUparm);
        const Mat3 r_rlowarm = src_world(kMhrRLowarm);
        const Mat3 r_rwrist = src_world(kMhrRWrist);

        const Mat3 r_lupleg = src_world(kMhrLUpleg);
        const Mat3 r_llowleg = src_world(kMhrLLowleg);
        const Mat3 r_lfoot = src_world(kMhrLFoot);
        const Mat3 r_lball = src_world(kMhrLBall);

        const Mat3 r_rupleg = src_world(kMhrRUpleg);
        const Mat3 r_rlowleg = src_world(kMhrRLowleg);
        const Mat3 r_rfoot = src_world(kMhrRFoot);
        const Mat3 r_rball = src_world(kMhrRBall);

        const bool l_uparm_vis = j_vis(kMhrLUparm) || j_vis(kMhrLLowarm);
        const bool l_lowarm_vis = j_vis(kMhrLLowarm) || j_vis(kMhrLWrist);
        const bool l_wrist_vis = j_vis(kMhrLWrist);

        const bool r_uparm_vis = j_vis(kMhrRUparm) || j_vis(kMhrRLowarm);
        const bool r_lowarm_vis = j_vis(kMhrRLowarm) || j_vis(kMhrRWrist);
        const bool r_wrist_vis = j_vis(kMhrRWrist);

        const bool l_upleg_vis = j_vis(kMhrLUpleg) || j_vis(kMhrLLowleg);
        const bool l_lowleg_vis = j_vis(kMhrLLowleg) || j_vis(kMhrLFoot);
        const bool l_foot_vis = j_vis(kMhrLFoot) || j_vis(kMhrLBall);
        const bool l_ball_vis = j_vis(kMhrLBall);

        const bool r_upleg_vis = j_vis(kMhrRUpleg) || j_vis(kMhrRLowleg);
        const bool r_lowleg_vis = j_vis(kMhrRLowleg) || j_vis(kMhrRFoot);
        const bool r_foot_vis = j_vis(kMhrRFoot) || j_vis(kMhrRBall);
        const bool r_ball_vis = j_vis(kMhrRBall);

        struct BoneDef
        {
            const char* name;
            const char* parent;
            Mat3 world_rot;
            bool visible;
            bool mask_if_hidden;
        };

        std::vector<BoneDef> defs{
            {"root",         "",              r_root,                              j_vis(kMhrRoot), false},

            {"spine05",      "root",          slerp_mat3(r_root, r_sp0, 0.5f),     j_vis(kMhrSpine0), false},
            {"spine04",      "spine05",       r_sp0,                               j_vis(kMhrSpine0), false},
            {"spine03",      "spine04",       r_sp1,                               j_vis(kMhrSpine1), false},
            {"spine02",      "spine03",       r_sp2,                               j_vis(kMhrSpine2), false},
            {"spine01",      "spine02",       r_sp3,                               j_vis(kMhrSpine3), false},

            {"neck01",       "spine01",       slerp_mat3(r_sp3, r_neck, 1.0f / 3.0f), j_vis(kMhrNeck), true},
            {"neck02",       "neck01",        slerp_mat3(r_sp3, r_neck, 2.0f / 3.0f), j_vis(kMhrNeck), true},
            {"neck03",       "neck02",        r_neck,                              j_vis(kMhrNeck), true},
            {"head",         "neck03",        r_head,                              j_vis(kMhrHead), true},

            {"clavicle.L",   "spine01",       r_lclav,                             j_vis(kMhrLClavicle) || l_uparm_vis, true},
            {"shoulder01.L", "clavicle.L",    r_lclav,                             j_vis(kMhrLClavicle) || l_uparm_vis, true},
            {"upperarm01.L", "shoulder01.L",  r_luparm,                            l_uparm_vis, true},
            {"upperarm02.L", "upperarm01.L",  r_luparm,                            l_uparm_vis, true},
            {"lowerarm01.L", "upperarm02.L",  r_llowarm,                           l_lowarm_vis, true},
            {"lowerarm02.L", "lowerarm01.L",  r_llowarm,                           l_lowarm_vis, true},
            {"wrist.L",      "lowerarm02.L",  r_lwrist,                            l_wrist_vis, true},

            {"clavicle.R",   "spine01",       r_rclav,                             j_vis(kMhrRClavicle) || r_uparm_vis, true},
            {"shoulder01.R", "clavicle.R",    r_rclav,                             j_vis(kMhrRClavicle) || r_uparm_vis, true},
            {"upperarm01.R", "shoulder01.R",  r_ruparm,                            r_uparm_vis, true},
            {"upperarm02.R", "upperarm01.R",  r_ruparm,                            r_uparm_vis, true},
            {"lowerarm01.R", "upperarm02.R",  r_rlowarm,                           r_lowarm_vis, true},
            {"lowerarm02.R", "lowerarm01.R",  r_rlowarm,                           r_lowarm_vis, true},
            {"wrist.R",      "lowerarm02.R",  r_rwrist,                            r_wrist_vis, true},

            {"pelvis.L",     "root",          r_root,                              j_vis(kMhrRoot), false},
            {"upperleg01.L", "pelvis.L",      r_lupleg,                            l_upleg_vis, true},
            {"upperleg02.L", "upperleg01.L",  r_lupleg,                            l_upleg_vis, true},
            {"lowerleg01.L", "upperleg02.L",  r_llowleg,                           l_lowleg_vis, true},
            {"lowerleg02.L", "lowerleg01.L",  r_llowleg,                           l_lowleg_vis, true},
            {"foot.L",       "lowerleg02.L",  r_lfoot,                             l_foot_vis, true},
            {"toe2-1.L",     "foot.L",        r_lball,                             l_ball_vis, true},

            {"pelvis.R",     "root",          r_root,                              j_vis(kMhrRoot), false},
            {"upperleg01.R", "pelvis.R",      r_rupleg,                            r_upleg_vis, true},
            {"upperleg02.R", "upperleg01.R",  r_rupleg,                            r_upleg_vis, true},
            {"lowerleg01.R", "upperleg02.R",  r_rlowleg,                           r_lowleg_vis, true},
            {"lowerleg02.R", "lowerleg01.R",  r_rlowleg,                           r_lowleg_vis, true},
            {"foot.R",       "lowerleg02.R",  r_rfoot,                             r_foot_vis, true},
            {"toe2-1.R",     "foot.R",        r_rball,                             r_ball_vis, true}
        };

        if (include_hands)
        {
            const std::array<BoneDef, 38> hand_defs{{
                {"finger1-1.L",   "wrist.L",       src_world(kMhrLThumb1),  l_wrist_vis && j_vis(kMhrLThumb1), true},
                {"finger1-2.L",   "finger1-1.L",   src_world(kMhrLThumb2),  l_wrist_vis && j_vis(kMhrLThumb2), true},
                {"finger1-3.L",   "finger1-2.L",   src_world(kMhrLThumb3),  l_wrist_vis && j_vis(kMhrLThumb3), true},
                {"metacarpal1.L", "wrist.L",       r_lwrist,               l_wrist_vis, true},
                {"finger2-1.L",   "metacarpal1.L", src_world(kMhrLIndex1),  l_wrist_vis && j_vis(kMhrLIndex1), true},
                {"finger2-2.L",   "finger2-1.L",   src_world(kMhrLIndex2),  l_wrist_vis && j_vis(kMhrLIndex2), true},
                {"finger2-3.L",   "finger2-2.L",   src_world(kMhrLIndex3),  l_wrist_vis && j_vis(kMhrLIndex3), true},
                {"metacarpal2.L", "wrist.L",       r_lwrist,               l_wrist_vis, true},
                {"finger3-1.L",   "metacarpal2.L", src_world(kMhrLMiddle1), l_wrist_vis && j_vis(kMhrLMiddle1), true},
                {"finger3-2.L",   "finger3-1.L",   src_world(kMhrLMiddle2), l_wrist_vis && j_vis(kMhrLMiddle2), true},
                {"finger3-3.L",   "finger3-2.L",   src_world(kMhrLMiddle3), l_wrist_vis && j_vis(kMhrLMiddle3), true},
                {"metacarpal3.L", "wrist.L",       r_lwrist,               l_wrist_vis, true},
                {"finger4-1.L",   "metacarpal3.L", src_world(kMhrLRing1),   l_wrist_vis && j_vis(kMhrLRing1), true},
                {"finger4-2.L",   "finger4-1.L",   src_world(kMhrLRing2),   l_wrist_vis && j_vis(kMhrLRing2), true},
                {"finger4-3.L",   "finger4-2.L",   src_world(kMhrLRing3),   l_wrist_vis && j_vis(kMhrLRing3), true},
                {"metacarpal4.L", "wrist.L",       src_world(kMhrLPinky0),  l_wrist_vis, true},
                {"finger5-1.L",   "metacarpal4.L", src_world(kMhrLPinky1),  l_wrist_vis && j_vis(kMhrLPinky1), true},
                {"finger5-2.L",   "finger5-1.L",   src_world(kMhrLPinky2),  l_wrist_vis && j_vis(kMhrLPinky2), true},
                {"finger5-3.L",   "finger5-2.L",   src_world(kMhrLPinky3),  l_wrist_vis && j_vis(kMhrLPinky3), true},

                {"finger1-1.R",   "wrist.R",       src_world(kMhrRThumb1),  r_wrist_vis && j_vis(kMhrRThumb1), true},
                {"finger1-2.R",   "finger1-1.R",   src_world(kMhrRThumb2),  r_wrist_vis && j_vis(kMhrRThumb2), true},
                {"finger1-3.R",   "finger1-2.R",   src_world(kMhrRThumb3),  r_wrist_vis && j_vis(kMhrRThumb3), true},
                {"metacarpal1.R", "wrist.R",       r_rwrist,               r_wrist_vis, true},
                {"finger2-1.R",   "metacarpal1.R", src_world(kMhrRIndex1),  r_wrist_vis && j_vis(kMhrRIndex1), true},
                {"finger2-2.R",   "finger2-1.R",   src_world(kMhrRIndex2),  r_wrist_vis && j_vis(kMhrRIndex2), true},
                {"finger2-3.R",   "finger2-2.R",   src_world(kMhrRIndex3),  r_wrist_vis && j_vis(kMhrRIndex3), true},
                {"metacarpal2.R", "wrist.R",       r_rwrist,               r_wrist_vis, true},
                {"finger3-1.R",   "metacarpal2.R", src_world(kMhrRMiddle1), r_wrist_vis && j_vis(kMhrRMiddle1), true},
                {"finger3-2.R",   "finger3-1.R",   src_world(kMhrRMiddle2), r_wrist_vis && j_vis(kMhrRMiddle2), true},
                {"finger3-3.R",   "finger3-2.R",   src_world(kMhrRMiddle3), r_wrist_vis && j_vis(kMhrRMiddle3), true},
                {"metacarpal3.R", "wrist.R",       r_rwrist,               r_wrist_vis, true},
                {"finger4-1.R",   "metacarpal3.R", src_world(kMhrRRing1),   r_wrist_vis && j_vis(kMhrRRing1), true},
                {"finger4-2.R",   "finger4-1.R",   src_world(kMhrRRing2),   r_wrist_vis && j_vis(kMhrRRing2), true},
                {"finger4-3.R",   "finger4-2.R",   src_world(kMhrRRing3),   r_wrist_vis && j_vis(kMhrRRing3), true},
                {"metacarpal4.R", "wrist.R",       src_world(kMhrRPinky0),  r_wrist_vis, true},
                {"finger5-1.R",   "metacarpal4.R", src_world(kMhrRPinky1),  r_wrist_vis && j_vis(kMhrRPinky1), true},
                {"finger5-2.R",   "finger5-1.R",   src_world(kMhrRPinky2),  r_wrist_vis && j_vis(kMhrRPinky2), true},
                {"finger5-3.R",   "finger5-2.R",   src_world(kMhrRPinky3),  r_wrist_vis && j_vis(kMhrRPinky3), true}
            }};
            defs.insert(defs.end(), hand_defs.begin(), hand_defs.end());
        }

        const float rx = pred_joint_coords[kMhrRoot * 3 + 0];
        const float ry = pred_joint_coords[kMhrRoot * 3 + 1];
        const float rz = pred_joint_coords[kMhrRoot * 3 + 2];

        DefaultPose pose;
        pose.skeleton_type = "default";
        pose.root_translation = {rx, -rz, -ry};
        pose.offscreen_masked = visibility.check_visibility && visibility.mask_offscreen;
        pose.bones.reserve(defs.size());

        std::unordered_map<std::string, Mat3> world_by_name;
        world_by_name.reserve(defs.size());

        for (const auto& def : defs)
        {
            Mat3 parent_world{
                1.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 1.0f
            };
            if (def.parent[0] != 0)
            {
                const auto pit = world_by_name.find(def.parent);
                if (pit == world_by_name.end())
                    throw std::runtime_error(std::string("Missing parent bone: ") + def.parent);
                parent_world = pit->second;
            }

            const bool masked =
                visibility.check_visibility &&
                visibility.mask_offscreen &&
                def.mask_if_hidden &&
                !def.visible;

            const Mat3 effective_world = masked ? parent_world : def.world_rot;
            world_by_name.emplace(def.name, effective_world);

            const Mat3 local_rot = (def.parent[0] == 0)
                ? effective_world
                : mat3_transpose_mul(parent_world, effective_world);

            DefaultBonePose bp;
            bp.name = def.name;
            bp.parent = def.parent;
            bp.local_quat_wxyz = mat3_to_quat_wxyz(local_rot);
            bp.world_quat_wxyz = mat3_to_quat_wxyz(effective_world);
            bp.visible = def.visible;
            pose.bones.push_back(std::move(bp));
        }

        return pose;
    }

    nlohmann::json to_default_pose_json(const DefaultPose& pose)
    {
        nlohmann::json bone_rotations = nlohmann::json::object();
        nlohmann::json bone_world_rotations = nlohmann::json::object();
        nlohmann::json bone_rotation_modes = nlohmann::json::object();
        nlohmann::json bone_visibility = nlohmann::json::object();
        nlohmann::json bone_parents = nlohmann::json::object();
        nlohmann::json bone_translations = nlohmann::json::object();

        for (const auto& bone : pose.bones)
        {
            bone_rotations[bone.name] = bone.local_quat_wxyz;
            bone_world_rotations[bone.name] = bone.world_quat_wxyz;
            bone_rotation_modes[bone.name] = "QUATERNION";
            bone_visibility[bone.name] = bone.visible;
            bone_parents[bone.name] = bone.parent;
        }
        bone_translations["root"] = pose.root_translation;

        return {
            {"skeleton_type", pose.skeleton_type},
            {"coordinate_frame", pose.coordinate_frame},
            {"has_ik_bones", false},
            {"offscreen_masked", pose.offscreen_masked},
            {"bone_rotations", std::move(bone_rotations)},
            {"bone_world_rotations", std::move(bone_world_rotations)},
            {"bone_rotation_modes", std::move(bone_rotation_modes)},
            {"bone_visibility", std::move(bone_visibility)},
            {"bone_parents", std::move(bone_parents)},
            {"bone_translations", std::move(bone_translations)}
        };
    }
}
