#pragma once

#include <span>
#include <vector>

namespace sam3d
{
    std::vector<float> rotation_6d_to_matrix(std::span<const float> rot6d);

    std::vector<float> matrix_to_euler_zyx(std::span<const float> matrices);

    std::vector<float> euler_xyz_to_matrix(std::span<const float> angles);

    std::vector<float> euler_xzy_to_matrix(std::span<const float> angles);

    std::vector<float> matrix_to_euler_xzy(std::span<const float> matrices);

    std::vector<float> rotation_angle_difference(
        std::span<const float> first,
        std::span<const float> second
    );

    std::vector<float> fix_wrist_euler(std::span<const float> wrist_xzy);
}
