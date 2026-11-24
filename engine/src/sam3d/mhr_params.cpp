#include "sam3d/mhr_params.hpp"
#include "sam3d/rotations.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace sam3d
{
    namespace
    {
        constexpr std::array<std::array<std::size_t, 3>, 23> kBody3DofIndices{{
            {0, 2, 4},
            {6, 8, 10},
            {12, 13, 14},
            {15, 16, 17},
            {18, 19, 20},
            {21, 22, 23},
            {24, 25, 26},
            {27, 28, 29},
            {34, 35, 36},
            {37, 38, 39},
            {44, 45, 46},
            {53, 54, 55},
            {64, 65, 66},
            {85, 69, 73},
            {86, 70, 79},
            {87, 71, 82},
            {88, 72, 76},
            {91, 92, 93},
            {112, 96, 100},
            {113, 97, 106},
            {114, 98, 109},
            {115, 99, 103},
            {130, 131, 132}
        }};

        constexpr std::array<std::size_t, 58> kBody1DofIndices{{
            1, 3, 5, 7, 9, 11, 30, 31, 32, 33,
            40, 41, 42, 43, 47, 48, 49, 50, 51, 52,
            56, 57, 58, 59, 60, 61, 62, 63, 67, 68,
            74, 75, 77, 78, 80, 81, 83, 84, 89, 90,
            94, 95, 101, 102, 104, 105, 107, 108, 110, 111,
            116, 117, 118, 119, 120, 121, 122, 123
        }};

        constexpr std::array<int, 16> kHandDofs{{
            3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1
        }};

        std::size_t check_batch_width(
            std::span<const float> data,
            std::size_t width,
            const char* label
        )
        {
            if (data.empty() || data.size() % width != 0)
            {
                throw std::runtime_error(
                    std::string(label) + " must have length N * " +
                    std::to_string(width)
                );
            }
            return data.size() / width;
        }
    }

    namespace
    {
        constexpr std::array<const char*, 72> kFaceExpressionNames{{
            "browLowerer_L",
            "browLowerer_R",
            "cheekPuff_L",
            "cheekPuff_R",
            "cheekRaiser_L",
            "cheekRaiser_R",
            "cheekSuck_L",
            "cheekSuck_R",
            "chinRaiser_B",
            "chinRaiser_T",
            "dimpler_L",
            "dimpler_R",
            "eyesClosed_L",
            "eyesClosed_R",
            "eyesLookDown_L",
            "eyesLookDown_R",
            "eyesLookLeft_L",
            "eyesLookLeft_R",
            "eyesLookRight_L",
            "eyesLookRight_R",
            "eyesLookUp_L",
            "eyesLookUp_R",
            "innerBrowRaiser_L",
            "innerBrowRaiser_R",
            "jawDrop",
            "jawSidewaysLeft",
            "jawSidewaysRight",
            "jawThrust",
            "lidTightener_L",
            "lidTightener_R",
            "lipCornerDepressor_L",
            "lipCornerDepressor_R",
            "lipCornerPuller_L",
            "lipCornerPuller_R",
            "lipFunneler_LB",
            "lipFunneler_LT",
            "lipFunneler_RB",
            "lipFunneler_RT",
            "lipPressor_L",
            "lipPressor_R",
            "lipPucker_L",
            "lipPucker_R",
            "lipStretcher_L",
            "lipStretcher_R",
            "lipSuck_LB",
            "lipSuck_LT",
            "lipSuck_RB",
            "lipSuck_RT",
            "lipTightener_L",
            "lipTightener_R",
            "lipsToward_LB",
            "lipsToward_LT",
            "lipsToward_RB",
            "lipsToward_RT",
            "lowerLipDepressor_L",
            "lowerLipDepressor_R",
            "mouthLeft",
            "mouthRight",
            "nasolabialFurrow_L",
            "nasolabialFurrow_R",
            "noseWrinkler_L",
            "noseWrinkler_R",
            "nostrilCompressor_L",
            "nostrilCompressor_R",
            "nostrilDilator_L",
            "nostrilDilator_R",
            "outerBrowRaiser_L",
            "outerBrowRaiser_R",
            "upperLidRaiser_L",
            "upperLidRaiser_R",
            "upperLipRaiser_L",
            "upperLipRaiser_R",
        }};
    }

    std::span<const char* const> face_expression_names() noexcept
    {
        return kFaceExpressionNames;
    }

    std::vector<float> compact_cont_to_body(std::span<const float> continuous)
    {
        const std::size_t batch = check_batch_width(
            continuous, kBodyContPoseCount, "body_continuous"
        );

        constexpr std::size_t k3DofJoints = kBody3DofIndices.size();
        constexpr std::size_t k3DofContWidth = k3DofJoints * 6;
        constexpr std::size_t k1DofCount = kBody1DofIndices.size();

        std::vector<float> rot6d(batch * k3DofContWidth);
        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* src = continuous.data() + b * kBodyContPoseCount;
            std::copy_n(src, k3DofContWidth, rot6d.data() + b * k3DofContWidth);
        }

        const auto mats = rotation_6d_to_matrix(rot6d);
        const auto eulers_zyx = matrix_to_euler_zyx(mats);

        std::vector<float> result(batch * kBodyPoseCount, 0.0f);
        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* src = continuous.data() + b * kBodyContPoseCount;
            const float* eul = eulers_zyx.data() + b * k3DofJoints * 3;
            float* dst = result.data() + b * kBodyPoseCount;

            for (std::size_t j = 0; j < k3DofJoints; ++j)
            {
                dst[kBody3DofIndices[j][0]] = eul[j * 3 + 2];
                dst[kBody3DofIndices[j][1]] = eul[j * 3 + 1];
                dst[kBody3DofIndices[j][2]] = eul[j * 3 + 0];
            }

            const float* one_d = src + k3DofContWidth;
            for (std::size_t i = 0; i < k1DofCount; ++i)
            {
                dst[kBody1DofIndices[i]] = std::atan2(
                    one_d[i * 2 + 0], one_d[i * 2 + 1]
                );
            }

            const float* translations = one_d + k1DofCount * 2;
            for (std::size_t i = 0; i < 6; ++i)
                dst[124 + i] = translations[i];

            // Match reference overwrite behavior for BODY_HAND_INDICES [62..115] and [-3:]
            for (std::size_t i = 62; i < 116; ++i)
                dst[i] = 0.0f;
            dst[130] = 0.0f;
            dst[131] = 0.0f;
            dst[132] = 0.0f;
        }

        return result;
    }

    std::vector<float> compact_cont_to_hand(std::span<const float> continuous)
    {
        const std::size_t batch = check_batch_width(
            continuous, kHandContPoseCount, "hand_continuous"
        );

        std::vector<float> result(batch * kHandPoseSingleCount, 0.0f);
        std::vector<float> three_6d(batch * 5 * 6);

        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* src = continuous.data() + b * kHandContPoseCount;
            std::size_t cont_off = 0;
            std::size_t three_idx = 0;
            for (const int dof : kHandDofs)
            {
                const std::size_t width = static_cast<std::size_t>(dof) * 2;
                if (dof == 3)
                {
                    std::copy_n(
                        src + cont_off,
                        6,
                        three_6d.data() + (b * 5 + three_idx) * 6
                    );
                    ++three_idx;
                }
                cont_off += width;
            }
        }

        const auto eul_zyx = matrix_to_euler_zyx(rotation_6d_to_matrix(three_6d));

        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* src = continuous.data() + b * kHandContPoseCount;
            const float* eul = eul_zyx.data() + b * 5 * 3;
            float* dst = result.data() + b * kHandPoseSingleCount;

            std::size_t cont_off = 0;
            std::size_t out_off = 0;
            std::size_t three_idx = 0;

            for (const int dof : kHandDofs)
            {
                if (dof == 3)
                {
                    dst[out_off + 0] = eul[three_idx * 3 + 2];
                    dst[out_off + 1] = eul[three_idx * 3 + 1];
                    dst[out_off + 2] = eul[three_idx * 3 + 0];
                    ++three_idx;
                    cont_off += 6;
                    out_off += 3;
                }
                else
                {
                    for (int k = 0; k < dof; ++k)
                    {
                        dst[out_off + static_cast<std::size_t>(k)] = std::atan2(
                            src[cont_off + static_cast<std::size_t>(k) * 2 + 0],
                            src[cont_off + static_cast<std::size_t>(k) * 2 + 1]
                        );
                    }
                    cont_off += static_cast<std::size_t>(dof) * 2;
                    out_off += static_cast<std::size_t>(dof);
                }
            }
        }

        return result;
    }

    ModelParameterBuildResult build_mhr_model_parameters(
        const MhrModel& model,
        std::span<const float> global_rotation,
        std::span<const float> body_pose,
        std::span<const float> hand_pose,
        std::span<const float> scale,
        bool hand_model
    )
    {
        const std::size_t batch = check_batch_width(global_rotation, 3, "global_rotation");
        if (check_batch_width(body_pose, kBodyPoseCount, "body_pose") != batch ||
            check_batch_width(hand_pose, kHandPoseCount, "hand_pose") != batch ||
            check_batch_width(scale, kScaleParamCount, "scale") != batch)
        {
            throw std::runtime_error("MHR parameter batch sizes must match");
        }

        ModelParameterBuildResult result;
        result.parameters.assign(batch * kMhrModelParamCount, 0.0f);
        result.effective_rotation.assign(global_rotation.begin(), global_rotation.end());

        std::vector<float> global_translation(batch * 3, 0.0f);

        if (hand_model)
        {
            const auto source_mats = euler_xyz_to_matrix(global_rotation);
            const auto l2w = model.local_to_world_wrist();
            const auto rw = model.right_wrist_coords();
            const auto rc = model.root_coords();

            const std::array<float, 3> wrist_offset{
                rw[0] - rc[0], rw[1] - rc[1], rw[2] - rc[2]
            };

            std::vector<float> eff_mats(batch * 9);
            for (std::size_t b = 0; b < batch; ++b)
            {
                const float* sm = source_mats.data() + b * 9;
                float* em = eff_mats.data() + b * 9;
                for (std::size_t r = 0; r < 3; ++r)
                {
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        em[r * 3 + c] =
                            sm[r * 3 + 0] * l2w[0 * 3 + c] +
                            sm[r * 3 + 1] * l2w[1 * 3 + c] +
                            sm[r * 3 + 2] * l2w[2 * 3 + c];
                    }
                }

                for (std::size_t r = 0; r < 3; ++r)
                {
                    const float dot =
                        em[r * 3 + 0] * wrist_offset[0] +
                        em[r * 3 + 1] * wrist_offset[1] +
                        em[r * 3 + 2] * wrist_offset[2];
                    global_translation[b * 3 + r] = -(dot + rc[r]);
                }
            }

            const auto eff_zyx = matrix_to_euler_zyx(eff_mats);
            for (std::size_t b = 0; b < batch; ++b)
            {
                result.effective_rotation[b * 3 + 0] = eff_zyx[b * 3 + 2];
                result.effective_rotation[b * 3 + 1] = eff_zyx[b * 3 + 1];
                result.effective_rotation[b * 3 + 2] = eff_zyx[b * 3 + 0];
            }
        }

        const auto hp_mean = model.hand_pose_mean();
        const auto hp_comp = model.hand_pose_components();
        const auto sc_mean = model.scale_mean();
        const auto sc_comp = model.scale_components();
        const auto left_idx = model.hand_joint_indices_left();
        const auto right_idx = model.hand_joint_indices_right();
        const auto nonhand = model.nonhand_param_indices();

        std::vector<float> left_cont(batch * kHandContPoseCount);
        std::vector<float> right_cont(batch * kHandContPoseCount);

        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* hp = hand_pose.data() + b * kHandPoseCount;
            const float* left = hp;
            const float* right = hp + kHandContPoseCount;

            float* lc = left_cont.data() + b * kHandContPoseCount;
            float* rc_out = right_cont.data() + b * kHandContPoseCount;

            for (std::size_t j = 0; j < kHandContPoseCount; ++j)
            {
                float ls = hp_mean[j];
                float rs = hp_mean[j];
                for (std::size_t k = 0; k < kHandContPoseCount; ++k)
                {
                    const float w = hp_comp[k * kHandContPoseCount + j];
                    ls += left[k] * w;
                    rs += right[k] * w;
                }
                lc[j] = ls;
                rc_out[j] = rs;
            }
        }

        const auto left_params = compact_cont_to_hand(left_cont);
        const auto right_params = compact_cont_to_hand(right_cont);

        for (std::size_t b = 0; b < batch; ++b)
        {
            float* dst = result.parameters.data() + b * kMhrModelParamCount;
            const float* gt = global_translation.data() + b * 3;
            const float* er = result.effective_rotation.data() + b * 3;
            const float* bp = body_pose.data() + b * kBodyPoseCount;

            dst[0] = gt[0] * 10.0f;
            dst[1] = gt[1] * 10.0f;
            dst[2] = gt[2] * 10.0f;
            dst[3] = er[0];
            dst[4] = er[1];
            dst[5] = er[2];
            std::copy_n(bp, 130, dst + 6);

            const float* lp = left_params.data() + b * kHandPoseSingleCount;
            const float* rp = right_params.data() + b * kHandPoseSingleCount;
            for (std::size_t i = 0; i < kHandPoseSingleCount; ++i)
            {
                dst[static_cast<std::size_t>(left_idx[i])] = lp[i];
                dst[static_cast<std::size_t>(right_idx[i])] = rp[i];
            }

            const float* sc = scale.data() + b * kScaleParamCount;
            float* actual_scale = dst + 136;
            for (std::size_t j = 0; j < 68; ++j)
            {
                float s = sc_mean[j];
                for (std::size_t k = 0; k < kScaleParamCount; ++k)
                    s += sc[k] * sc_comp[k * 68 + j];
                actual_scale[j] = s;
            }

            if (hand_model)
            {
                for (const std::int32_t idx : nonhand)
                    dst[static_cast<std::size_t>(idx)] = 0.0f;
            }
        }

        return result;
    }

    DecodedMhrOutput decode_raw_mhr(
        const MhrModel& model,
        std::span<const float> raw_mhr_parameters,
        std::span<const float> raw_camera,
        bool hand_model,
        bool keypoints_only
    )
    {
        const std::size_t batch = check_batch_width(
            raw_mhr_parameters, kRawMhrParamCount, "raw_mhr_parameters"
        );
        if (check_batch_width(raw_camera, kRawCameraCount, "raw_camera") != batch)
            throw std::runtime_error("raw_camera batch size must match raw_mhr_parameters");

        DecodedMhrOutput out;
        out.batch_size = batch;
        out.raw_mhr_parameters.assign(raw_mhr_parameters.begin(), raw_mhr_parameters.end());
        out.pred_pose_raw.resize(batch * kPoseRawCount);
        out.pred_cam.assign(raw_camera.begin(), raw_camera.end());
        out.shape.resize(batch * kMhrShapeCoeffCount);
        out.scale.resize(batch * kScaleParamCount);
        out.hand.resize(batch * kHandPoseCount);
        out.face.assign(batch * kMhrFaceCoeffCount, 0.0f);
        out.face_coeffs.assign(batch * kMhrFaceCoeffCount, 0.0f);

        std::vector<float> global_6d(batch * 6);
        std::vector<float> body_cont(batch * kBodyContPoseCount);

        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* src = raw_mhr_parameters.data() + b * kRawMhrParamCount;
            std::copy_n(src, kPoseRawCount, out.pred_pose_raw.data() + b * kPoseRawCount);
            std::copy_n(src, 6, global_6d.data() + b * 6);
            std::copy_n(src + 6, kBodyContPoseCount, body_cont.data() + b * kBodyContPoseCount);
            std::copy_n(src + 266, kMhrShapeCoeffCount, out.shape.data() + b * kMhrShapeCoeffCount);
            std::copy_n(src + 311, kScaleParamCount, out.scale.data() + b * kScaleParamCount);
            std::copy_n(src + 339, kHandPoseCount, out.hand.data() + b * kHandPoseCount);
            // The head emits 72 face coefficients at [447:519]. They are
            // decoded into out.face_coeffs (exported as face_expression);
            // forward() intentionally runs with the zeroed out.face so the
            // default geometry stays bit-identical to the parity golden.
            std::copy_n(src + 447, kMhrFaceCoeffCount, out.face_coeffs.data() + b * kMhrFaceCoeffCount);
        }

        out.global_rot = matrix_to_euler_zyx(rotation_6d_to_matrix(global_6d));
        out.body_pose = compact_cont_to_body(body_cont);

        auto built = build_mhr_model_parameters(
            model,
            out.global_rot,
            out.body_pose,
            out.hand,
            out.scale,
            hand_model
        );
        out.mhr_model_params = std::move(built.parameters);

        if (keypoints_only)
        {
            auto kp = model.forward_keypoints(out.shape, out.mhr_model_params, out.face);
            for (std::size_t i = 0; i + 2 < kp.size(); i += 3)
            {
                kp[i + 0] *= 0.01f;
                kp[i + 1] *= -0.01f;
                kp[i + 2] *= -0.01f;
            }
            out.pred_keypoints_3d = std::move(kp);
        }
        else
        {
            auto geometry = model.forward(out.shape, out.mhr_model_params, out.face).camera_space();
            out.pred_keypoints_3d = std::move(geometry.keypoints);
            out.pred_vertices = std::move(geometry.vertices);
            out.pred_joint_coords = std::move(geometry.joint_coords);
            out.joint_global_rots = std::move(geometry.joint_rotations);
        }

        if (hand_model)
        {
            for (std::size_t b = 0; b < batch; ++b)
            {
                float* kp = out.pred_keypoints_3d.data() + b * kMhrKeypointCount * 3;
                std::fill_n(kp, 21 * 3, 0.0f);
                std::fill_n(kp + 42 * 3, (kMhrKeypointCount - 42) * 3, 0.0f);
            }
        }

        return out;
    }

    std::vector<float> previous_estimate(const DecodedMhrOutput& output)
    {
        const std::size_t batch = output.batch_size;
        std::vector<float> out(batch * kPreviousEstimateCount);

        for (std::size_t b = 0; b < batch; ++b)
        {
            float* dst = out.data() + b * kPreviousEstimateCount;
            std::size_t off = 0;

            auto append = [&](const std::vector<float>& src, std::size_t width)
            {
                std::copy_n(src.data() + b * width, width, dst + off);
                off += width;
            };

            append(output.pred_pose_raw, kPoseRawCount);
            append(output.shape, kMhrShapeCoeffCount);
            append(output.scale, kScaleParamCount);
            append(output.hand, kHandPoseCount);
            append(output.face, kMhrFaceCoeffCount);
            append(output.pred_cam, kRawCameraCount);
        }

        return out;
    }

    std::vector<float> fused_local_wrist(
        std::span<const float> predicted_global,
        std::span<const float> wrist_zero
    )
    {
        const std::size_t n = check_batch_width(predicted_global, 9, "predicted_global");
        if (check_batch_width(wrist_zero, 9, "wrist_zero") != n)
            throw std::runtime_error("fused_local_wrist batch sizes must match");

        std::vector<float> out(n * 9);
        for (std::size_t i = 0; i < n; ++i)
        {
            const float* wz = wrist_zero.data() + i * 9;
            const float* pg = predicted_global.data() + i * 9;
            float* dst = out.data() + i * 9;

            // wrist_zero^T @ predicted_global
            for (std::size_t r = 0; r < 3; ++r)
            {
                for (std::size_t c = 0; c < 3; ++c)
                {
                    dst[r * 3 + c] =
                        wz[0 * 3 + r] * pg[0 * 3 + c] +
                        wz[1 * 3 + r] * pg[1 * 3 + c] +
                        wz[2 * 3 + r] * pg[2 * 3 + c];
                }
            }
        }
        return out;
    }
}
