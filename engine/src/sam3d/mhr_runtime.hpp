#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace sam3d
{
    inline constexpr std::uint32_t kLbsMagic = 0x4C425300u;
    inline constexpr std::uint32_t kLbsVersion = 3u;
    inline constexpr std::uint32_t kCorrectivesMagic = 0x43524543u;
    inline constexpr std::uint32_t kCorrectivesVersion = 1u;
    inline constexpr std::uint32_t kHandRuntimeMagic = 0x48414E44u;
    inline constexpr std::uint32_t kHandRuntimeVersion = 1u;

    inline constexpr std::size_t kMhrJointCount = 127;
    inline constexpr std::size_t kMhrSkinEntryCount = 51337;
    inline constexpr std::size_t kMhrVertexCount = 18439;
    inline constexpr std::size_t kMhrShapeCoeffCount = 45;
    inline constexpr std::size_t kMhrFaceCoeffCount = 72;
    inline constexpr std::size_t kMhrModelParamCount = 204;
    inline constexpr std::size_t kMhrParameterColumnCount = 249;
    inline constexpr std::size_t kMhrKeypointCount = 70;
    inline constexpr std::size_t kMhrCorrectiveFeatureCount = 750;
    inline constexpr std::size_t kMhrCorrectiveHiddenCount = 3000;
    inline constexpr std::size_t kMhrNonhandParamCount = 145;

    struct MhrCameraOutput
    {
        std::size_t batch_size = 0;
        std::vector<float> vertices;         // [batch, 18439, 3] metres
        std::vector<float> keypoints;        // [batch, 70, 3] metres
        std::vector<float> joint_coords;     // [batch, 127, 3] metres
        std::vector<float> joint_rotations;  // [batch, 127, 3, 3]
    };

    struct MhrOutput
    {
        std::size_t batch_size = 0;
        std::vector<float> vertices;           // [batch, 18439, 3] cm
        std::vector<float> skeleton;           // [batch, 127, 8]
        std::vector<float> keypoints;          // [batch, 70, 3] cm
        std::vector<float> joint_coords;       // [batch, 127, 3] cm
        std::vector<float> joint_quaternions;  // [batch, 127, 4] XYZW
        std::vector<float> joint_scales;       // [batch, 127]
        std::vector<float> joint_rotations;    // [batch, 127, 3, 3]

        MhrCameraOutput camera_space() const;
    };

    void export_mhr_scene_obj(
        const std::filesystem::path& obj_path,
        std::size_t batch_size,
        std::span<const float> camera_vertices,
        std::span<const float> camera_joint_coords,
        std::span<const float> pred_cam_t,
        std::span<const std::int32_t> joint_parents
    );

    void export_mhr_obj(
        const std::filesystem::path& obj_path,
        std::span<const float> camera_vertices,
        std::span<const float> camera_joint_coords,
        std::span<const std::int32_t> joint_parents
    );

    std::vector<float> quaternion_xyzw_to_matrix(
        std::span<const float> quaternions
    );

    class MhrModel
    {
    public:
        static MhrModel from_directory(const std::filesystem::path& directory);

        static MhrModel load(
            const std::filesystem::path& lbs_path,
            const std::filesystem::path& correctives_path,
            const std::filesystem::path& keypoint_mapping_path,
            const std::filesystem::path& hand_runtime_path
        );

        MhrOutput forward(
            std::span<const float> identity_coeffs,
            std::span<const float> model_parameters,
            std::span<const float> face_expression_coeffs,
            bool apply_correctives = true
        ) const;

        // Keypoints only: [batch, 70, 3] in cm, identical in meaning to forward(...).keypoints.
        // Evaluates only the vertices the keypoint mapping references (skinning, blendshapes and
        // correctives are restricted to them), so it is much cheaper than forward().
        std::vector<float> forward_keypoints(
            std::span<const float> identity_coeffs,
            std::span<const float> model_parameters,
            std::span<const float> face_expression_coeffs,
            bool apply_correctives = true
        ) const;

        std::span<const float> scale_mean() const noexcept { return scale_mean_; }
        std::span<const float> scale_components() const noexcept { return scale_components_; }
        std::span<const float> hand_pose_mean() const noexcept { return hand_pose_mean_; }
        std::span<const float> hand_pose_components() const noexcept { return hand_pose_components_; }
        std::span<const std::int32_t> hand_joint_indices_left() const noexcept { return hand_joint_indices_left_; }
        std::span<const std::int32_t> hand_joint_indices_right() const noexcept { return hand_joint_indices_right_; }
        std::span<const float> joint_rotation() const noexcept { return joint_rotation_; }
        std::span<const float> right_wrist_coords() const noexcept { return right_wrist_coords_; }
        std::span<const float> root_coords() const noexcept { return root_coords_; }
        std::span<const float> local_to_world_wrist() const noexcept { return local_to_world_wrist_; }
        std::span<const std::int32_t> nonhand_param_indices() const noexcept { return nonhand_param_indices_; }
        std::span<const std::int32_t> joint_parents() const noexcept { return joint_parents_; }

    private:
        struct SparseLinear
        {
            std::size_t input_width = 0;
            std::size_t output_width = 0;
            std::vector<std::int32_t> rows;
            std::vector<std::int32_t> columns;
            std::vector<float> values;
        };

        std::vector<float> parameter_transform_;         // [127 * 7, 249]
        std::vector<float> joint_offsets_;               // [127, 3]
        std::vector<float> joint_prerotations_;          // [127, 4]
        std::vector<std::int32_t> joint_parents_;        // [127]
        std::vector<float> inverse_bind_pose_;           // [127, 8]
        std::vector<std::int32_t> skin_joint_indices_;   // [51337]
        std::vector<float> skin_weights_;                // [51337]
        std::vector<std::int32_t> skin_vertex_indices_;  // [51337]
        std::vector<float> base_shape_;                  // [18439, 3]
        std::vector<float> shape_vectors_;               // [45, 18439, 3]
        std::vector<float> face_vectors_;                // [72, 18439, 3]
        std::vector<float> scale_mean_;                  // [68]
        std::vector<float> scale_components_;            // [28, 68]
        std::vector<float> hand_pose_mean_;              // [54]
        std::vector<float> hand_pose_components_;        // [54, 54]
        std::vector<std::int32_t> hand_joint_indices_left_;   // [27]
        std::vector<std::int32_t> hand_joint_indices_right_;  // [27]

        SparseLinear corr_layer1_;
        SparseLinear corr_layer2_;
        SparseLinear keypoint_mapping_;

        // Tables for forward_keypoints(), built once after loading.
        struct KeypointFastPath
        {
            std::vector<std::int32_t> vertex_ids;    // sorted unique vertices the mapping references
            std::vector<std::int32_t> vertex_slot;   // [kMhrVertexCount] -> compact slot or -1
            std::vector<std::int32_t> skin_entries;  // skin entry indices whose vertex is referenced
            SparseLinear corrective_layer2;          // layer 2 restricted to referenced vertices
            SparseLinear keypoint_mapping;           // columns remapped to compact vertex slots
        };
        KeypointFastPath keypoint_fast_;

        std::vector<float> joint_rotation_;                   // [127, 3, 3]
        std::vector<float> right_wrist_coords_;               // [3]
        std::vector<float> root_coords_;                      // [3]
        std::vector<float> local_to_world_wrist_;             // [3, 3]
        std::vector<std::int32_t> nonhand_param_indices_;     // [145]

        // Per-call scratch reused by forward()/forward_keypoints()/
        // extract_keypoints() so the hot path does not re-allocate the
        // ~220 KB temporaries on every inference. Each buffer is fully
        // overwritten before it is read, and no two forward passes may run
        // concurrently on a single MhrModel instance.
        mutable std::vector<float> scratch_unposed_;
        mutable std::vector<float> scratch_transposed_in_;
        mutable std::vector<float> scratch_verts_;

        void load_lbs(const std::filesystem::path& path);
        void load_correctives(const std::filesystem::path& path);
        void load_keypoints(const std::filesystem::path& path);
        void load_hand_runtime(const std::filesystem::path& path);
        void build_keypoint_fast_path();

        std::vector<float> evaluate_pose_correctives(
            std::size_t batch,
            std::span<const float> joint_parameters
        ) const;

        std::vector<float> evaluate_pose_correctives(
            std::size_t batch,
            std::span<const float> joint_parameters,
            const SparseLinear& layer2
        ) const;

        std::vector<float> extract_keypoints(
            std::size_t batch,
            std::span<const float> vertices,
            std::span<const float> joint_coords
        ) const;
    };
}
