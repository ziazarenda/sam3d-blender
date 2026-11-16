#include "sam3d/rotations.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <numbers>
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

    void expect_mat_close(
        const std::vector<float>& a,
        const std::vector<float>& b,
        float tol,
        const char* label
    )
    {
        if (a.size() != b.size())
            throw std::runtime_error(std::string(label) + ": size mismatch");
        for (std::size_t i = 0; i < a.size(); ++i)
            expect_close(a[i], b[i], tol, label);
    }
}

int main()
{
    try
    {
        // 1. 6D -> SO(3)
        const std::vector<float> rot6d{
            0.0f, 2.0f, 0.0f,
            -3.0f, 1.0f, 0.0f
        };
        const auto m6 = sam3d::rotation_6d_to_matrix(rot6d);
        // Column 0 = (0,1,0), Column 1 = (1,0,0), Column 2 = (0,0,-1)
        const std::vector<float> expected_m6{
            0.0f, -1.0f, 0.0f,
            1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f
        };
        expect_mat_close(m6, expected_m6, 1e-5f, "rotation_6d_to_matrix");

        // 2. ZYX <-> XYZ round-trip (general + gimbal lock)
        const std::vector<float> xyz{0.35f, -0.42f, 0.78f};
        const auto m_xyz = sam3d::euler_xyz_to_matrix(xyz);
        const auto zyx = sam3d::matrix_to_euler_zyx(m_xyz);
        expect_close(zyx[0], xyz[2], 1e-5f, "zyx z");
        expect_close(zyx[1], xyz[1], 1e-5f, "zyx y");
        expect_close(zyx[2], xyz[0], 1e-5f, "zyx x");

        constexpr float kHalfPi = std::numbers::pi_v<float> * 0.5f;
        const std::vector<float> xyz_gimbal{0.4f, kHalfPi, -0.9f};
        const auto m_gimbal = sam3d::euler_xyz_to_matrix(xyz_gimbal);
        const auto zyx_gimbal = sam3d::matrix_to_euler_zyx(m_gimbal);
        const auto m_gimbal_rebuilt = sam3d::euler_xyz_to_matrix(
            std::vector<float>{zyx_gimbal[2], zyx_gimbal[1], zyx_gimbal[0]}
        );
        expect_mat_close(m_gimbal_rebuilt, m_gimbal, 1e-4f, "zyx gimbal lock");

        // 3. XZY <-> matrix_to_euler_xzy round-trip (general + gimbal lock)
        const std::vector<float> xzy{-0.25f, 0.51f, -0.63f};
        const auto m_xzy = sam3d::euler_xzy_to_matrix(xzy);
        const auto xzy_back = sam3d::matrix_to_euler_xzy(m_xzy);
        expect_close(xzy_back[0], xzy[0], 1e-5f, "xzy x");
        expect_close(xzy_back[1], xzy[1], 1e-5f, "xzy z");
        expect_close(xzy_back[2], xzy[2], 1e-5f, "xzy y");

        const std::vector<float> xzy_gimbal{0.3f, kHalfPi, 0.7f};
        const auto m_xzy_g = sam3d::euler_xzy_to_matrix(xzy_gimbal);
        const auto xzy_g_back = sam3d::matrix_to_euler_xzy(m_xzy_g);
        const auto m_xzy_g_rebuilt = sam3d::euler_xzy_to_matrix(xzy_g_back);
        expect_mat_close(m_xzy_g_rebuilt, m_xzy_g, 1e-4f, "xzy gimbal lock");

        // 4. Angle difference
        const std::vector<float> eye{1, 0, 0, 0, 1, 0, 0, 0, 1};
        const auto rot_z90 = sam3d::euler_xyz_to_matrix(std::vector<float>{0.0f, 0.0f, kHalfPi});
        const auto diff0 = sam3d::rotation_angle_difference(eye, eye);
        const auto diff90 = sam3d::rotation_angle_difference(eye, rot_z90);
        expect_close(diff0[0], 0.0f, 1e-5f, "angle diff 0");
        expect_close(diff90[0], kHalfPi, 1e-5f, "angle diff 90");

        // 5. fix_wrist_euler preserves in-bounds and wraps out-of-bounds equivalent
        const std::vector<float> good_wrist{-0.5f, 0.2f, 0.3f};
        const auto fixed_good = sam3d::fix_wrist_euler(good_wrist);
        expect_close(fixed_good[0], good_wrist[0], 1e-5f, "good wrist x");
        expect_close(fixed_good[1], good_wrist[1], 1e-5f, "good wrist z");
        expect_close(fixed_good[2], good_wrist[2], 1e-5f, "good wrist y");

        constexpr float kPi = std::numbers::pi_v<float>;
        const std::vector<float> wrapped_wrist{-0.5f + kPi, -0.2f - kPi, 0.3f - kPi};
        const auto fixed_bad = sam3d::fix_wrist_euler(wrapped_wrist);
        expect_close(fixed_bad[0], good_wrist[0], 1e-4f, "fixed wrist x");
        expect_close(fixed_bad[1], good_wrist[1], 1e-4f, "fixed wrist z");
        expect_close(fixed_bad[2], good_wrist[2], 1e-4f, "fixed wrist y");

        std::cout << "Rotation tests passed" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Rotation test failed: " << error.what() << std::endl;
        return 1;
    }
}
