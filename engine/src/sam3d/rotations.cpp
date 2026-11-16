#include "sam3d/rotations.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace sam3d
{
    namespace
    {
        std::size_t check_stride(
            std::span<const float> data,
            std::size_t stride,
            const char* label
        )
        {
            if (data.empty() || data.size() % stride != 0)
            {
                throw std::runtime_error(
                    std::string(label) + " length must be a non-zero multiple of " +
                    std::to_string(stride)
                );
            }
            return data.size() / stride;
        }

        std::array<float, 3> normalize3(
            float x,
            float y,
            float z
        ) noexcept
        {
            const float norm = std::sqrt(x * x + y * y + z * z);
            const float denom = std::max(norm, 1e-12f);
            return {x / denom, y / denom, z / denom};
        }

        std::array<float, 3> cross3(
            const std::array<float, 3>& a,
            const std::array<float, 3>& b
        ) noexcept
        {
            return {
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0]
            };
        }
    }

    std::vector<float> rotation_6d_to_matrix(std::span<const float> rot6d)
    {
        const std::size_t n = check_stride(rot6d, 6, "rot6d");
        std::vector<float> out(n * 9);

        for (std::size_t i = 0; i < n; ++i)
        {
            const float* d = rot6d.data() + i * 6;
            const auto first = normalize3(d[0], d[1], d[2]);
            const auto c3 = cross3(first, {d[3], d[4], d[5]});
            const auto third = normalize3(c3[0], c3[1], c3[2]);
            const auto second = cross3(third, first);

            float* m = out.data() + i * 9;
            m[0] = first[0];
            m[1] = second[0];
            m[2] = third[0];
            m[3] = first[1];
            m[4] = second[1];
            m[5] = third[1];
            m[6] = first[2];
            m[7] = second[2];
            m[8] = third[2];
        }

        return out;
    }

    std::vector<float> matrix_to_euler_zyx(std::span<const float> matrices)
    {
        const std::size_t n = check_stride(matrices, 9, "matrices");
        std::vector<float> out(n * 3);

        for (std::size_t i = 0; i < n; ++i)
        {
            const float* m = matrices.data() + i * 9;
            const float sy = std::sqrt(m[0] * m[0] + m[3] * m[3]);
            const bool singular = sy < 1e-6f;

            float x = std::atan2(m[7], m[8]);
            const float y = std::atan2(-m[6], sy);
            float z = std::atan2(m[3], m[0]);

            if (singular)
            {
                x = std::atan2(-m[5], m[4]);
                z = 0.0f;
            }

            out[i * 3 + 0] = z;
            out[i * 3 + 1] = y;
            out[i * 3 + 2] = x;
        }

        return out;
    }

    std::vector<float> euler_xyz_to_matrix(std::span<const float> angles)
    {
        const std::size_t n = check_stride(angles, 3, "angles");
        std::vector<float> out(n * 9);

        for (std::size_t i = 0; i < n; ++i)
        {
            const float x = angles[i * 3 + 0];
            const float y = angles[i * 3 + 1];
            const float z = angles[i * 3 + 2];

            const float cx = std::cos(x), sx = std::sin(x);
            const float cy = std::cos(y), sy = std::sin(y);
            const float cz = std::cos(z), sz = std::sin(z);

            float* m = out.data() + i * 9;
            m[0] = cy * cz;
            m[1] = -cx * sz + sx * sy * cz;
            m[2] = sx * sz + cx * sy * cz;
            m[3] = cy * sz;
            m[4] = cx * cz + sx * sy * sz;
            m[5] = -sx * cz + cx * sy * sz;
            m[6] = -sy;
            m[7] = sx * cy;
            m[8] = cx * cy;
        }

        return out;
    }

    std::vector<float> euler_xzy_to_matrix(std::span<const float> angles)
    {
        const std::size_t n = check_stride(angles, 3, "angles");
        std::vector<float> out(n * 9);

        for (std::size_t i = 0; i < n; ++i)
        {
            const float x = angles[i * 3 + 0];
            const float z = angles[i * 3 + 1];
            const float y = angles[i * 3 + 2];

            const float cx = std::cos(x), sx = std::sin(x);
            const float cz = std::cos(z), sz = std::sin(z);
            const float cy = std::cos(y), sy = std::sin(y);

            float* m = out.data() + i * 9;
            m[0] = cz * cy;
            m[1] = -sz;
            m[2] = cz * sy;
            m[3] = cx * sz * cy + sx * sy;
            m[4] = cx * cz;
            m[5] = cx * sz * sy - sx * cy;
            m[6] = sx * sz * cy - cx * sy;
            m[7] = sx * cz;
            m[8] = sx * sz * sy + cx * cy;
        }

        return out;
    }

    std::vector<float> matrix_to_euler_xzy(std::span<const float> matrices)
    {
        const std::size_t n = check_stride(matrices, 9, "matrices");
        std::vector<float> out(n * 3);

        for (std::size_t i = 0; i < n; ++i)
        {
            const float* m = matrices.data() + i * 9;
            const float z = std::asin(std::clamp(-m[1], -1.0f, 1.0f));
            const float cos_z = std::cos(z);
            const bool regular = std::abs(cos_z) > 1e-7f;

            const float x = regular
                ? std::atan2(m[7], m[4])
                : std::atan2(-m[5], m[8]);
            const float y = regular
                ? std::atan2(m[2], m[0])
                : 0.0f;

            out[i * 3 + 0] = x;
            out[i * 3 + 1] = z;
            out[i * 3 + 2] = y;
        }

        return out;
    }

    std::vector<float> rotation_angle_difference(
        std::span<const float> first,
        std::span<const float> second
    )
    {
        const std::size_t n1 = check_stride(first, 9, "first");
        const std::size_t n2 = check_stride(second, 9, "second");
        if (n1 != n2)
            throw std::runtime_error("rotation_angle_difference batch sizes must match");

        std::vector<float> out(n1);
        for (std::size_t i = 0; i < n1; ++i)
        {
            const float* a = first.data() + i * 9;
            const float* b = second.data() + i * 9;

            float trace = 0.0f;
            for (std::size_t k = 0; k < 9; ++k)
                trace += a[k] * b[k];

            out[i] = std::acos(std::clamp((trace - 1.0f) * 0.5f, -1.0f, 1.0f));
        }

        return out;
    }

    std::vector<float> fix_wrist_euler(std::span<const float> wrist_xzy)
    {
        const std::size_t n = check_stride(wrist_xzy, 3, "wrist_xzy");
        std::vector<float> out(n * 3);

        constexpr float kPi = std::numbers::pi_v<float>;
        constexpr std::array<std::array<float, 2>, 3> kLimits{{
            {-2.2f, 1.0f},
            {-2.2f, 1.5f},
            {-1.2f, 1.5f}
        }};

        auto violation = [&](const std::array<float, 3>& cand)
        {
            float err = 0.0f;
            for (std::size_t idx = 0; idx < 3; ++idx)
            {
                const float lo = std::max(kLimits[idx][0] - cand[idx], 0.0f);
                const float hi = std::max(cand[idx] - kLimits[idx][1], 0.0f);
                err += lo * lo + hi * hi;
            }
            return err;
        };

        for (std::size_t i = 0; i < n; ++i)
        {
            const std::array<float, 3> wrist{
                wrist_xzy[i * 3 + 0],
                wrist_xzy[i * 3 + 1],
                wrist_xzy[i * 3 + 2]
            };

            const std::array<float, 3> alt{
                std::atan2(std::sin(wrist[0] + kPi), std::cos(wrist[0] + kPi)),
                std::atan2(std::sin(-(wrist[1] + kPi)), std::cos(-(wrist[1] + kPi))),
                std::atan2(std::sin(wrist[2] + kPi), std::cos(wrist[2] + kPi))
            };

            const auto& chosen = (violation(alt) < violation(wrist)) ? alt : wrist;
            out[i * 3 + 0] = chosen[0];
            out[i * 3 + 1] = chosen[1];
            out[i * 3 + 2] = chosen[2];
        }

        return out;
    }
}
