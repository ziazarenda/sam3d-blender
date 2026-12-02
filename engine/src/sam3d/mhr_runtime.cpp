#include "sam3d/mhr_runtime.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace sam3d
{
    namespace
    {
        static_assert(
            std::endian::native == std::endian::little,
            "MhrModel binary loader requires a little-endian host"
        );

        struct BinaryReader
        {
            std::ifstream stream;
            std::uint64_t total_bytes = 0;
            std::uint64_t offset = 0;
            std::string label;

            BinaryReader(const std::filesystem::path& path, std::string lbl)
                : label(std::move(lbl))
            {
                std::error_code ec;
                if (!std::filesystem::is_regular_file(path, ec) || ec)
                    throw std::runtime_error("Missing " + label + ": " + path.string());

                total_bytes = std::filesystem::file_size(path, ec);
                if (ec)
                    throw std::runtime_error("Cannot stat " + label + ": " + path.string());
                if (total_bytes == 0)
                    throw std::runtime_error("Empty " + label + ": " + path.string());

                stream.open(path, std::ios::binary);
                if (!stream)
                    throw std::runtime_error("Cannot open " + label + ": " + path.string());
            }

            template <typename T>
            std::vector<T> read_vec(std::size_t count, const char* field_name)
            {
                const std::uint64_t bytes =
                    static_cast<std::uint64_t>(count) * sizeof(T);

                if (bytes > total_bytes - offset)
                {
                    throw std::runtime_error(
                        label + " is truncated while reading " + field_name
                    );
                }

                std::vector<T> data(count);
                if (bytes > 0)
                {
                    stream.read(
                        reinterpret_cast<char*>(data.data()),
                        static_cast<std::streamsize>(bytes)
                    );
                    if (!stream)
                        throw std::runtime_error(
                            "Read failure in " + label + " at " + field_name
                        );
                }
                offset += bytes;
                return data;
            }

            template <typename T, std::size_t N>
            std::array<T, N> read_array(const char* field_name)
            {
                const std::uint64_t bytes =
                    static_cast<std::uint64_t>(N) * sizeof(T);

                if (bytes > total_bytes - offset)
                {
                    throw std::runtime_error(
                        label + " header is truncated at " + field_name
                    );
                }

                std::array<T, N> data{};
                stream.read(
                    reinterpret_cast<char*>(data.data()),
                    static_cast<std::streamsize>(bytes)
                );
                if (!stream)
                    throw std::runtime_error(
                        "Read failure in " + label + " at " + field_name
                    );
                offset += bytes;
                return data;
            }

            void ensure_eof() const
            {
                if (offset != total_bytes)
                {
                    throw std::runtime_error(
                        label + " has " +
                        std::to_string(total_bytes - offset) +
                        " unexpected trailing bytes"
                    );
                }
            }
        };

        void ensure_all_finite(std::span<const float> values, const char* label)
        {
            for (const float v : values)
            {
                if (!std::isfinite(v))
                    throw std::runtime_error(
                        std::string(label) + " contains NaN or infinity"
                    );
            }
        }

        std::size_t validate_batch(
            std::span<const float> values,
            std::size_t width,
            const char* label
        )
        {
            if (values.empty() || values.size() % width != 0)
            {
                throw std::runtime_error(
                    std::string(label) + " must have length N * " +
                    std::to_string(width)
                );
            }
            ensure_all_finite(values, label);
            return values.size() / width;
        }

        void validate_sparse_rows(
            std::span<const std::int32_t> rows,
            std::size_t output_width,
            const char* label
        )
        {
            std::int32_t prev = -1;
            for (const std::int32_t r : rows)
            {
                if (r < 0 || static_cast<std::size_t>(r) >= output_width)
                    throw std::runtime_error(
                        std::string(label) + " has an out-of-range row index"
                    );
                if (r < prev)
                    throw std::runtime_error(
                        std::string(label) + " rows are not sorted"
                    );
                prev = r;
            }
        }

        void validate_sparse_columns(
            std::span<const std::int32_t> columns,
            std::size_t input_width,
            const char* label
        )
        {
            for (const std::int32_t c : columns)
            {
                if (c < 0 || static_cast<std::size_t>(c) >= input_width)
                    throw std::runtime_error(
                        std::string(label) + " has an out-of-range column index"
                    );
            }
        }

        std::array<float, 4> quat_mul(
            const std::array<float, 4>& a,
            const std::array<float, 4>& b
        ) noexcept
        {
            const float ax = a[0], ay = a[1], az = a[2], aw = a[3];
            const float bx = b[0], by = b[1], bz = b[2], bw = b[3];
            return {
                bx * aw + bw * ax + bz * ay - by * az,
                by * aw - bz * ax + bw * ay + bx * az,
                bz * aw + by * ax - bx * ay + bw * az,
                bw * aw - bx * ax - by * ay - bz * az
            };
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

        std::array<float, 3> quat_rotate(
            const std::array<float, 4>& q,
            const std::array<float, 3>& v
        ) noexcept
        {
            const std::array<float, 3> q_xyz{q[0], q[1], q[2]};
            const float qw = q[3];
            const auto c1 = cross3(q_xyz, v);
            const std::array<float, 3> t{2.0f * c1[0], 2.0f * c1[1], 2.0f * c1[2]};
            const auto c2 = cross3(q_xyz, t);
            return {
                v[0] + qw * t[0] + c2[0],
                v[1] + qw * t[1] + c2[1],
                v[2] + qw * t[2] + c2[2]
            };
        }

        std::array<float, 4> euler_xyz_to_quat(
            float rx,
            float ry,
            float rz
        ) noexcept
        {
            const float hx = rx * 0.5f;
            const float hy = ry * 0.5f;
            const float hz = rz * 0.5f;

            const std::array<float, 4> qx{std::sin(hx), 0.0f, 0.0f, std::cos(hx)};
            const std::array<float, 4> qy{0.0f, std::sin(hy), 0.0f, std::cos(hy)};
            const std::array<float, 4> qz{0.0f, 0.0f, std::sin(hz), std::cos(hz)};

            return quat_mul(quat_mul(qz, qy), qx);
        }

        void run_sparse_linear(
            std::size_t batch,
            std::span<const float> inputs,
            std::size_t input_width,
            const std::vector<std::int32_t>& rows,
            const std::vector<std::int32_t>& columns,
            const std::vector<float>& values,
            std::span<float> outputs,
            std::size_t output_width
        )
        {
            std::fill(outputs.begin(), outputs.end(), 0.0f);
            const std::size_t nnz = rows.size();
            if (nnz == 0)
                return;

            for (std::size_t b = 0; b < batch; ++b)
            {
                const float* in_row = inputs.data() + b * input_width;
                float* out_row = outputs.data() + b * output_width;

                std::size_t k = 0;
                while (k < nnz)
                {
                    const std::int32_t row = rows[k];
                    float acc = 0.0f;
                    while (k < nnz && rows[k] == row)
                    {
                        acc += in_row[columns[k]] * values[k];
                        ++k;
                    }
                    out_row[row] = acc;
                }
            }
        }
    }

    MhrCameraOutput MhrOutput::camera_space() const
    {
        MhrCameraOutput result;
        result.batch_size = batch_size;
        result.vertices = vertices;
        result.keypoints = keypoints;
        result.joint_coords = joint_coords;
        result.joint_rotations = joint_rotations;

        auto to_camera = [](std::vector<float>& coords)
        {
            for (std::size_t i = 0; i < coords.size(); i += 3)
            {
                coords[i + 0] *= 0.01f;
                coords[i + 1] *= -0.01f;
                coords[i + 2] *= -0.01f;
            }
        };

        to_camera(result.vertices);
        to_camera(result.keypoints);
        to_camera(result.joint_coords);
        return result;
    }

    std::vector<float> quaternion_xyzw_to_matrix(
        std::span<const float> quaternions
    )
    {
        if (quaternions.empty() || quaternions.size() % 4 != 0)
            throw std::runtime_error(
                "quaternions must have length N * 4 in XYZW order"
            );

        const std::size_t count = quaternions.size() / 4;
        std::vector<float> matrices(count * 9);

        for (std::size_t i = 0; i < count; ++i)
        {
            const float x = quaternions[i * 4 + 0];
            const float y = quaternions[i * 4 + 1];
            const float z = quaternions[i * 4 + 2];
            const float w = quaternions[i * 4 + 3];

            if (!std::isfinite(x) || !std::isfinite(y) ||
                !std::isfinite(z) || !std::isfinite(w))
            {
                throw std::runtime_error("quaternions contain NaN or infinity");
            }

            const float norm = std::sqrt(x * x + y * y + z * z + w * w);
            if (norm <= 1e-12f)
                throw std::runtime_error("quaternions contain a zero norm");

            const float inv = 1.0f / norm;
            const float nx = x * inv;
            const float ny = y * inv;
            const float nz = z * inv;
            const float nw = w * inv;

            float* m = matrices.data() + i * 9;
            m[0] = 1.0f - 2.0f * (ny * ny + nz * nz);
            m[1] = 2.0f * (nx * ny - nz * nw);
            m[2] = 2.0f * (nx * nz + ny * nw);
            m[3] = 2.0f * (nx * ny + nz * nw);
            m[4] = 1.0f - 2.0f * (nx * nx + nz * nz);
            m[5] = 2.0f * (ny * nz - nx * nw);
            m[6] = 2.0f * (nx * nz - ny * nw);
            m[7] = 2.0f * (ny * nz + nx * nw);
            m[8] = 1.0f - 2.0f * (nx * nx + ny * ny);
        }

        return matrices;
    }

    MhrModel MhrModel::from_directory(const std::filesystem::path& directory)
    {
        return load(
            directory / "body_model.lbs",
            directory / "correctives.bin",
            directory / "keypoint_mapping.bin",
            directory / "hand_runtime.bin"
        );
    }

    MhrModel MhrModel::load(
        const std::filesystem::path& lbs_path,
        const std::filesystem::path& correctives_path,
        const std::filesystem::path& keypoint_mapping_path,
        const std::filesystem::path& hand_runtime_path
    )
    {
        MhrModel model;
        model.load_lbs(lbs_path);
        model.load_correctives(correctives_path);
        model.load_keypoints(keypoint_mapping_path);
        model.load_hand_runtime(hand_runtime_path);
        model.build_keypoint_fast_path();
        return model;
    }

    void MhrModel::load_lbs(const std::filesystem::path& path)
    {
        BinaryReader reader(path, "MHR LBS artifact");
        const auto h = reader.read_array<std::uint32_t, 8>("header");

        if (h[0] != kLbsMagic || h[1] != kLbsVersion ||
            h[2] != kMhrJointCount || h[3] != kMhrSkinEntryCount ||
            h[4] != kMhrVertexCount || h[5] != kMhrShapeCoeffCount ||
            h[6] != kMhrFaceCoeffCount || h[7] != kMhrParameterColumnCount)
        {
            throw std::runtime_error("Unsupported MHR LBS header in " + path.string());
        }

        parameter_transform_ = reader.read_vec<float>(
            kMhrJointCount * 7 * kMhrParameterColumnCount, "parameter_transform"
        );
        joint_offsets_ = reader.read_vec<float>(kMhrJointCount * 3, "joint_offsets");
        joint_prerotations_ = reader.read_vec<float>(kMhrJointCount * 4, "joint_prerotations");
        joint_parents_ = reader.read_vec<std::int32_t>(kMhrJointCount, "joint_parents");
        inverse_bind_pose_ = reader.read_vec<float>(kMhrJointCount * 8, "inverse_bind_pose");
        skin_joint_indices_ = reader.read_vec<std::int32_t>(kMhrSkinEntryCount, "skin_joint_indices");
        skin_weights_ = reader.read_vec<float>(kMhrSkinEntryCount, "skin_weights");
        skin_vertex_indices_ = reader.read_vec<std::int32_t>(kMhrSkinEntryCount, "skin_vertex_indices");
        base_shape_ = reader.read_vec<float>(kMhrVertexCount * 3, "base_shape");
        shape_vectors_ = reader.read_vec<float>(
            kMhrShapeCoeffCount * kMhrVertexCount * 3, "shape_vectors"
        );
        face_vectors_ = reader.read_vec<float>(
            kMhrFaceCoeffCount * kMhrVertexCount * 3, "face_vectors"
        );
        scale_mean_ = reader.read_vec<float>(68, "scale_mean");
        scale_components_ = reader.read_vec<float>(28 * 68, "scale_components");
        hand_pose_mean_ = reader.read_vec<float>(54, "hand_pose_mean");
        hand_pose_components_ = reader.read_vec<float>(54 * 54, "hand_pose_components");
        hand_joint_indices_left_ = reader.read_vec<std::int32_t>(27, "hand_joint_indices_left");
        hand_joint_indices_right_ = reader.read_vec<std::int32_t>(27, "hand_joint_indices_right");

        reader.ensure_eof();

        if (joint_parents_[0] >= 0)
            throw std::runtime_error("MHR joint parents are not topologically ordered");
        for (std::size_t j = 1; j < kMhrJointCount; ++j)
        {
            if (joint_parents_[j] >= static_cast<std::int32_t>(j))
                throw std::runtime_error("MHR joint parents are not topologically ordered");
        }

        for (const std::int32_t j : skin_joint_indices_)
        {
            if (j < 0 || static_cast<std::size_t>(j) >= kMhrJointCount)
                throw std::runtime_error("MHR skin data has an out-of-range joint");
        }
        for (const std::int32_t v : skin_vertex_indices_)
        {
            if (v < 0 || static_cast<std::size_t>(v) >= kMhrVertexCount)
                throw std::runtime_error("MHR skin data has an out-of-range vertex");
        }

        // The hand joint indices are consumed as raw offsets into the
        // kMhrModelParamCount-wide parameter row, so an out-of-range value
        // would write past the end of the destination buffer.
        for (const std::int32_t j : hand_joint_indices_left_)
        {
            if (j < 0 || static_cast<std::size_t>(j) >= kMhrModelParamCount)
                throw std::runtime_error("MHR hand data has an out-of-range hand joint index");
        }
        for (const std::int32_t j : hand_joint_indices_right_)
        {
            if (j < 0 || static_cast<std::size_t>(j) >= kMhrModelParamCount)
                throw std::runtime_error("MHR hand data has an out-of-range hand joint index");
        }
    }

    void MhrModel::load_correctives(const std::filesystem::path& path)
    {
        BinaryReader reader(path, "MHR correctives artifact");
        const auto prefix = reader.read_array<std::uint32_t, 2>("magic_version");
        const auto hdr = reader.read_array<std::int32_t, 7>("header");

        if (prefix[0] != kCorrectivesMagic ||
            prefix[1] != kCorrectivesVersion ||
            hdr[0] != static_cast<std::int32_t>(kMhrJointCount) ||
            hdr[1] != static_cast<std::int32_t>(kMhrVertexCount) ||
            hdr[2] != static_cast<std::int32_t>(kMhrCorrectiveFeatureCount) ||
            hdr[3] != static_cast<std::int32_t>(kMhrCorrectiveHiddenCount) ||
            hdr[4] != static_cast<std::int32_t>(kMhrVertexCount * 3) ||
            hdr[5] < 0 || hdr[6] < 0)
        {
            throw std::runtime_error("Unsupported MHR correctives header in " + path.string());
        }

        const std::size_t nnz1 = static_cast<std::size_t>(hdr[5]);
        const std::size_t nnz2 = static_cast<std::size_t>(hdr[6]);

        corr_layer1_.input_width = static_cast<std::size_t>(hdr[2]);
        corr_layer1_.output_width = static_cast<std::size_t>(hdr[3]);
        corr_layer2_.input_width = static_cast<std::size_t>(hdr[3]);
        corr_layer2_.output_width = static_cast<std::size_t>(hdr[4]);

        corr_layer1_.rows = reader.read_vec<std::int32_t>(nnz1, "rows1");
        corr_layer1_.columns = reader.read_vec<std::int32_t>(nnz1, "columns1");
        corr_layer1_.values = reader.read_vec<float>(nnz1, "values1");
        corr_layer2_.rows = reader.read_vec<std::int32_t>(nnz2, "rows2");
        corr_layer2_.columns = reader.read_vec<std::int32_t>(nnz2, "columns2");
        corr_layer2_.values = reader.read_vec<float>(nnz2, "values2");

        reader.ensure_eof();

        validate_sparse_rows(corr_layer1_.rows, corr_layer1_.output_width, "corrective layer 1");
        validate_sparse_columns(corr_layer1_.columns, corr_layer1_.input_width, "corrective layer 1");
        validate_sparse_rows(corr_layer2_.rows, corr_layer2_.output_width, "corrective layer 2");
        validate_sparse_columns(corr_layer2_.columns, corr_layer2_.input_width, "corrective layer 2");
    }

    void MhrModel::load_keypoints(const std::filesystem::path& path)
    {
        BinaryReader reader(path, "MHR keypoint mapping");
        const auto h = reader.read_array<std::uint32_t, 3>("header");

        if (h[0] != kMhrKeypointCount ||
            h[1] != kMhrVertexCount + kMhrJointCount)
        {
            throw std::runtime_error("Unsupported MHR keypoint shape in " + path.string());
        }

        const std::size_t nnz = static_cast<std::size_t>(h[2]);
        const std::uint64_t expected_entry_bytes =
            static_cast<std::uint64_t>(nnz) * 12u;

        if (expected_entry_bytes > reader.total_bytes - reader.offset)
            throw std::runtime_error("MHR keypoint mapping is truncated");

        keypoint_mapping_.output_width = h[0];
        keypoint_mapping_.input_width = h[1];
        keypoint_mapping_.rows.resize(nnz);
        keypoint_mapping_.columns.resize(nnz);
        keypoint_mapping_.values.resize(nnz);

        struct RawEntry
        {
            std::int32_t row;
            std::int32_t column;
            float value;
        };
        static_assert(sizeof(RawEntry) == 12);

        const auto raw = reader.read_vec<RawEntry>(nnz, "keypoints");
        for (std::size_t i = 0; i < nnz; ++i)
        {
            keypoint_mapping_.rows[i] = raw[i].row;
            keypoint_mapping_.columns[i] = raw[i].column;
            keypoint_mapping_.values[i] = raw[i].value;
        }

        reader.ensure_eof();

        validate_sparse_rows(keypoint_mapping_.rows, keypoint_mapping_.output_width, "keypoint mapping");
        validate_sparse_columns(keypoint_mapping_.columns, keypoint_mapping_.input_width, "keypoint mapping");
    }

    void MhrModel::load_hand_runtime(const std::filesystem::path& path)
    {
        BinaryReader reader(path, "MHR hand runtime artifact");
        const auto h = reader.read_array<std::uint32_t, 4>("header");

        if (h[0] != kHandRuntimeMagic ||
            h[1] != kHandRuntimeVersion ||
            h[2] != kMhrJointCount ||
            h[3] != kMhrNonhandParamCount)
        {
            throw std::runtime_error("Unsupported MHR hand runtime header in " + path.string());
        }

        joint_rotation_ = reader.read_vec<float>(kMhrJointCount * 9, "joint_rotation");
        right_wrist_coords_ = reader.read_vec<float>(3, "right_wrist_coords");
        root_coords_ = reader.read_vec<float>(3, "root_coords");
        local_to_world_wrist_ = reader.read_vec<float>(9, "local_to_world_wrist");
        nonhand_param_indices_ = reader.read_vec<std::int32_t>(
            kMhrNonhandParamCount, "nonhand_param_indices"
        );

        reader.ensure_eof();

        std::array<bool, kMhrModelParamCount> seen{};
        for (const std::int32_t idx : nonhand_param_indices_)
        {
            if (idx < 0 || static_cast<std::size_t>(idx) >= kMhrModelParamCount)
                throw std::runtime_error("MHR hand runtime contains out-of-range non-hand parameter index");
            if (seen[static_cast<std::size_t>(idx)])
                throw std::runtime_error("MHR hand runtime contains duplicate non-hand parameter index");
            seen[static_cast<std::size_t>(idx)] = true;
        }

        ensure_all_finite(joint_rotation_, "MHR hand runtime joint_rotation");
        ensure_all_finite(right_wrist_coords_, "MHR hand runtime right_wrist_coords");
        ensure_all_finite(root_coords_, "MHR hand runtime root_coords");
        ensure_all_finite(local_to_world_wrist_, "MHR hand runtime local_to_world_wrist");
    }

    std::vector<float> MhrModel::evaluate_pose_correctives(
        std::size_t batch,
        std::span<const float> joint_parameters
    ) const
    {
        return evaluate_pose_correctives(batch, joint_parameters, corr_layer2_);
    }

    std::vector<float> MhrModel::evaluate_pose_correctives(
        std::size_t batch,
        std::span<const float> joint_parameters,
        const SparseLinear& layer2
    ) const
    {
        std::vector<float> features(batch * kMhrCorrectiveFeatureCount);

        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* jp_batch = joint_parameters.data() + b * kMhrJointCount * 7;
            float* feat = features.data() + b * kMhrCorrectiveFeatureCount;

            for (std::size_t j = 2; j < kMhrJointCount; ++j)
            {
                const float x = jp_batch[j * 7 + 3];
                const float y = jp_batch[j * 7 + 4];
                const float z = jp_batch[j * 7 + 5];

                const float cx = std::cos(x), sx = std::sin(x);
                const float cy = std::cos(y), sy = std::sin(y);
                const float cz = std::cos(z), sz = std::sin(z);

                const std::size_t out_idx = (j - 2) * 6;
                feat[out_idx + 0] = cz * cy - 1.0f;
                feat[out_idx + 1] = sz * cy;
                feat[out_idx + 2] = -sy;
                feat[out_idx + 3] = -sz * cx + cz * sy * sx;
                feat[out_idx + 4] = cz * cx + sz * sy * sx - 1.0f;
                feat[out_idx + 5] = cy * sx;
            }
        }

        std::vector<float> hidden(batch * corr_layer1_.output_width);
        run_sparse_linear(
            batch,
            features,
            corr_layer1_.input_width,
            corr_layer1_.rows,
            corr_layer1_.columns,
            corr_layer1_.values,
            hidden,
            corr_layer1_.output_width
        );

        for (float& v : hidden)
        {
            if (v < 0.0f)
                v = 0.0f;
        }

        std::vector<float> out(batch * layer2.output_width);
        run_sparse_linear(
            batch,
            hidden,
            layer2.input_width,
            layer2.rows,
            layer2.columns,
            layer2.values,
            out,
            layer2.output_width
        );

        return out;
    }

    std::vector<float> MhrModel::extract_keypoints(
        std::size_t batch,
        std::span<const float> vertices,
        std::span<const float> joint_coords
    ) const
    {
        const std::size_t total_points = kMhrVertexCount + kMhrJointCount;
        scratch_transposed_in_.resize(batch * 3 * total_points);
        std::vector<float>& transposed_in = scratch_transposed_in_;

        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* vb = vertices.data() + b * kMhrVertexCount * 3;
            const float* jb = joint_coords.data() + b * kMhrJointCount * 3;
            float* dst = transposed_in.data() + b * 3 * total_points;

            for (std::size_t c = 0; c < 3; ++c)
            {
                float* ch = dst + c * total_points;
                for (std::size_t v = 0; v < kMhrVertexCount; ++v)
                    ch[v] = vb[v * 3 + c];
                for (std::size_t j = 0; j < kMhrJointCount; ++j)
                    ch[kMhrVertexCount + j] = jb[j * 3 + c];
            }
        }

        std::vector<float> transposed_out(batch * 3 * kMhrKeypointCount);
        run_sparse_linear(
            batch * 3,
            transposed_in,
            total_points,
            keypoint_mapping_.rows,
            keypoint_mapping_.columns,
            keypoint_mapping_.values,
            transposed_out,
            kMhrKeypointCount
        );

        std::vector<float> keypoints(batch * kMhrKeypointCount * 3);
        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* src = transposed_out.data() + b * 3 * kMhrKeypointCount;
            float* dst = keypoints.data() + b * kMhrKeypointCount * 3;

            for (std::size_t k = 0; k < kMhrKeypointCount; ++k)
            {
                dst[k * 3 + 0] = src[0 * kMhrKeypointCount + k];
                dst[k * 3 + 1] = src[1 * kMhrKeypointCount + k];
                dst[k * 3 + 2] = src[2 * kMhrKeypointCount + k];
            }
        }

        return keypoints;
    }

    void MhrModel::build_keypoint_fast_path()
    {
        KeypointFastPath fast;
        fast.vertex_slot.assign(kMhrVertexCount, -1);

        for (const std::int32_t c : keypoint_mapping_.columns)
        {
            if (static_cast<std::size_t>(c) < kMhrVertexCount)
                fast.vertex_slot[static_cast<std::size_t>(c)] = 0;
        }
        for (std::size_t v = 0; v < kMhrVertexCount; ++v)
        {
            if (fast.vertex_slot[v] >= 0)
            {
                fast.vertex_slot[v] = static_cast<std::int32_t>(fast.vertex_ids.size());
                fast.vertex_ids.push_back(static_cast<std::int32_t>(v));
            }
        }
        const std::size_t nv = fast.vertex_ids.size();

        for (std::size_t s = 0; s < skin_vertex_indices_.size(); ++s)
        {
            if (fast.vertex_slot[static_cast<std::size_t>(skin_vertex_indices_[s])] >= 0)
                fast.skin_entries.push_back(static_cast<std::int32_t>(s));
        }

        // Corrective layer 2 output rows are vertex-major (row = vertex * 3 + axis).
        fast.corrective_layer2.input_width = corr_layer2_.input_width;
        fast.corrective_layer2.output_width = nv * 3;
        for (std::size_t k = 0; k < corr_layer2_.rows.size(); ++k)
        {
            const std::size_t row = static_cast<std::size_t>(corr_layer2_.rows[k]);
            const std::int32_t slot = fast.vertex_slot[row / 3];
            if (slot < 0)
                continue;
            fast.corrective_layer2.rows.push_back(
                static_cast<std::int32_t>(static_cast<std::size_t>(slot) * 3 + row % 3)
            );
            fast.corrective_layer2.columns.push_back(corr_layer2_.columns[k]);
            fast.corrective_layer2.values.push_back(corr_layer2_.values[k]);
        }

        fast.keypoint_mapping.input_width = nv + kMhrJointCount;
        fast.keypoint_mapping.output_width = keypoint_mapping_.output_width;
        fast.keypoint_mapping.rows = keypoint_mapping_.rows;
        fast.keypoint_mapping.values = keypoint_mapping_.values;
        fast.keypoint_mapping.columns.resize(keypoint_mapping_.columns.size());
        for (std::size_t k = 0; k < keypoint_mapping_.columns.size(); ++k)
        {
            const std::size_t c = static_cast<std::size_t>(keypoint_mapping_.columns[k]);
            fast.keypoint_mapping.columns[k] = c < kMhrVertexCount
                ? fast.vertex_slot[c]
                : static_cast<std::int32_t>(nv + (c - kMhrVertexCount));
        }

        keypoint_fast_ = std::move(fast);
    }

    std::vector<float> MhrModel::forward_keypoints(
        std::span<const float> identity_coeffs,
        std::span<const float> model_parameters,
        std::span<const float> face_expression_coeffs,
        bool apply_correctives
    ) const
    {
        const std::size_t batch = validate_batch(
            identity_coeffs, kMhrShapeCoeffCount, "identity_coeffs"
        );
        const std::size_t param_batch = validate_batch(
            model_parameters, kMhrModelParamCount, "model_parameters"
        );
        const std::size_t face_batch = validate_batch(
            face_expression_coeffs, kMhrFaceCoeffCount, "face_expression_coeffs"
        );
        if (param_batch != batch || face_batch != batch)
        {
            throw std::runtime_error(
                "identity, model-parameter, and expression batches must match"
            );
        }

        const KeypointFastPath& fast = keypoint_fast_;
        const std::size_t nv = fast.vertex_ids.size();
        const std::size_t v3 = kMhrVertexCount * 3;

        // Unposed shape, restricted to the referenced vertices.
        scratch_unposed_.resize(batch * nv * 3);
        std::vector<float>& unposed = scratch_unposed_;
        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* id = identity_coeffs.data() + b * kMhrShapeCoeffCount;
            const float* expr = face_expression_coeffs.data() + b * kMhrFaceCoeffCount;
            float* dst = unposed.data() + b * nv * 3;

            for (std::size_t i = 0; i < nv; ++i)
            {
                const std::size_t v = static_cast<std::size_t>(fast.vertex_ids[i]);
                for (std::size_t c = 0; c < 3; ++c)
                {
                    const std::size_t idx = v * 3 + c;
                    float acc = base_shape_[idx];
                    for (std::size_t k = 0; k < kMhrShapeCoeffCount; ++k)
                    {
                        if (id[k] != 0.0f)
                            acc += id[k] * shape_vectors_[k * v3 + idx];
                    }
                    for (std::size_t k = 0; k < kMhrFaceCoeffCount; ++k)
                    {
                        if (expr[k] != 0.0f)
                            acc += expr[k] * face_vectors_[k * v3 + idx];
                    }
                    dst[i * 3 + c] = acc;
                }
            }
        }

        const std::size_t jp_rows = kMhrJointCount * 7;
        std::vector<float> joint_parameters(batch * jp_rows, 0.0f);
        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* params = model_parameters.data() + b * kMhrModelParamCount;
            float* jp = joint_parameters.data() + b * jp_rows;

            for (std::size_t r = 0; r < jp_rows; ++r)
            {
                const float* row =
                    parameter_transform_.data() + r * kMhrParameterColumnCount;
                float sum = 0.0f;
                for (std::size_t c = 0; c < kMhrModelParamCount; ++c)
                    sum += params[c] * row[c];
                jp[r] = sum;
            }
        }

        if (apply_correctives)
        {
            const auto correctives = evaluate_pose_correctives(
                batch, joint_parameters, fast.corrective_layer2
            );
            for (std::size_t i = 0; i < unposed.size(); ++i)
                unposed[i] += correctives[i];
        }

        constexpr float kLn2 = 0.6931471824645996f;
        const std::size_t total_points = nv + kMhrJointCount;
        scratch_transposed_in_.resize(batch * 3 * total_points);
        std::vector<float>& transposed_in = scratch_transposed_in_;

        std::vector<float> tg(kMhrJointCount * 3);
        std::vector<float> rg(kMhrJointCount * 4);
        std::vector<float> sg(kMhrJointCount);
        std::vector<float> skin_scale(kMhrJointCount);
        std::vector<std::array<float, 4>> skin_rot(kMhrJointCount);
        std::vector<std::array<float, 3>> skin_trans(kMhrJointCount);
        scratch_verts_.resize(nv * 3);
        std::vector<float>& verts = scratch_verts_;

        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* jp = joint_parameters.data() + b * jp_rows;

            for (std::size_t j = 0; j < kMhrJointCount; ++j)
            {
                const std::array<float, 3> t_local{
                    joint_offsets_[j * 3 + 0] + jp[j * 7 + 0],
                    joint_offsets_[j * 3 + 1] + jp[j * 7 + 1],
                    joint_offsets_[j * 3 + 2] + jp[j * 7 + 2]
                };

                const std::array<float, 4> pre{
                    joint_prerotations_[j * 4 + 0],
                    joint_prerotations_[j * 4 + 1],
                    joint_prerotations_[j * 4 + 2],
                    joint_prerotations_[j * 4 + 3]
                };
                const auto r_local = quat_mul(
                    pre, euler_xyz_to_quat(jp[j * 7 + 3], jp[j * 7 + 4], jp[j * 7 + 5])
                );
                const float s_local = std::exp(jp[j * 7 + 6] * kLn2);

                const std::int32_t parent = joint_parents_[j];
                if (parent < 0)
                {
                    tg[j * 3 + 0] = t_local[0];
                    tg[j * 3 + 1] = t_local[1];
                    tg[j * 3 + 2] = t_local[2];

                    rg[j * 4 + 0] = r_local[0];
                    rg[j * 4 + 1] = r_local[1];
                    rg[j * 4 + 2] = r_local[2];
                    rg[j * 4 + 3] = r_local[3];

                    sg[j] = s_local;
                }
                else
                {
                    const std::size_t p = static_cast<std::size_t>(parent);
                    const float sp = sg[p];
                    const std::array<float, 4> rp{
                        rg[p * 4 + 0], rg[p * 4 + 1], rg[p * 4 + 2], rg[p * 4 + 3]
                    };

                    sg[j] = sp * s_local;
                    const auto r_glob = quat_mul(rp, r_local);
                    rg[j * 4 + 0] = r_glob[0];
                    rg[j * 4 + 1] = r_glob[1];
                    rg[j * 4 + 2] = r_glob[2];
                    rg[j * 4 + 3] = r_glob[3];

                    const auto rot_t = quat_rotate(rp, t_local);
                    tg[j * 3 + 0] = tg[p * 3 + 0] + sp * rot_t[0];
                    tg[j * 3 + 1] = tg[p * 3 + 1] + sp * rot_t[1];
                    tg[j * 3 + 2] = tg[p * 3 + 2] + sp * rot_t[2];
                }
            }

            for (std::size_t j = 0; j < kMhrJointCount; ++j)
            {
                const float* ib = inverse_bind_pose_.data() + j * 8;
                const std::array<float, 4> r_glob{
                    rg[j * 4 + 0], rg[j * 4 + 1], rg[j * 4 + 2], rg[j * 4 + 3]
                };
                const std::array<float, 4> ib_q{ib[3], ib[4], ib[5], ib[6]};
                const std::array<float, 3> ib_t{ib[0], ib[1], ib[2]};

                skin_scale[j] = sg[j] * ib[7];
                skin_rot[j] = quat_mul(r_glob, ib_q);
                const auto rot_ib = quat_rotate(r_glob, ib_t);
                skin_trans[j] = {
                    tg[j * 3 + 0] + sg[j] * rot_ib[0],
                    tg[j * 3 + 1] + sg[j] * rot_ib[1],
                    tg[j * 3 + 2] + sg[j] * rot_ib[2]
                };
            }

            const float* unp = unposed.data() + b * nv * 3;
            std::fill(verts.begin(), verts.end(), 0.0f);

            for (const std::int32_t entry : fast.skin_entries)
            {
                const std::size_t s = static_cast<std::size_t>(entry);
                const std::size_t j = static_cast<std::size_t>(skin_joint_indices_[s]);
                const std::size_t slot = static_cast<std::size_t>(
                    fast.vertex_slot[static_cast<std::size_t>(skin_vertex_indices_[s])]
                );
                const float w = skin_weights_[s];

                const std::array<float, 3> pt{
                    unp[slot * 3 + 0], unp[slot * 3 + 1], unp[slot * 3 + 2]
                };
                const auto rot_pt = quat_rotate(skin_rot[j], pt);
                const float sc = skin_scale[j];
                const auto& tr = skin_trans[j];

                verts[slot * 3 + 0] += w * (tr[0] + sc * rot_pt[0]);
                verts[slot * 3 + 1] += w * (tr[1] + sc * rot_pt[1]);
                verts[slot * 3 + 2] += w * (tr[2] + sc * rot_pt[2]);
            }

            float* dst = transposed_in.data() + b * 3 * total_points;
            for (std::size_t c = 0; c < 3; ++c)
            {
                float* ch = dst + c * total_points;
                for (std::size_t i = 0; i < nv; ++i)
                    ch[i] = verts[i * 3 + c];
                for (std::size_t j = 0; j < kMhrJointCount; ++j)
                    ch[nv + j] = tg[j * 3 + c];
            }
        }

        std::vector<float> transposed_out(batch * 3 * kMhrKeypointCount);
        run_sparse_linear(
            batch * 3,
            transposed_in,
            total_points,
            fast.keypoint_mapping.rows,
            fast.keypoint_mapping.columns,
            fast.keypoint_mapping.values,
            transposed_out,
            kMhrKeypointCount
        );

        std::vector<float> keypoints(batch * kMhrKeypointCount * 3);
        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* src = transposed_out.data() + b * 3 * kMhrKeypointCount;
            float* kdst = keypoints.data() + b * kMhrKeypointCount * 3;

            for (std::size_t k = 0; k < kMhrKeypointCount; ++k)
            {
                kdst[k * 3 + 0] = src[0 * kMhrKeypointCount + k];
                kdst[k * 3 + 1] = src[1 * kMhrKeypointCount + k];
                kdst[k * 3 + 2] = src[2 * kMhrKeypointCount + k];
            }
        }

        ensure_all_finite(keypoints, "MHR keypoints");
        return keypoints;
    }

    MhrOutput MhrModel::forward(
        std::span<const float> identity_coeffs,
        std::span<const float> model_parameters,
        std::span<const float> face_expression_coeffs,
        bool apply_correctives
    ) const
    {
        const std::size_t batch = validate_batch(
            identity_coeffs, kMhrShapeCoeffCount, "identity_coeffs"
        );
        const std::size_t param_batch = validate_batch(
            model_parameters, kMhrModelParamCount, "model_parameters"
        );
        const std::size_t face_batch = validate_batch(
            face_expression_coeffs, kMhrFaceCoeffCount, "face_expression_coeffs"
        );

        if (param_batch != batch || face_batch != batch)
        {
            throw std::runtime_error(
                "identity, model-parameter, and expression batches must match"
            );
        }

        const std::size_t v3 = kMhrVertexCount * 3;
        scratch_unposed_.resize(batch * v3);
        std::vector<float>& unposed = scratch_unposed_;
        for (std::size_t b = 0; b < batch; ++b)
        {
            float* dst = unposed.data() + b * v3;
            std::copy(base_shape_.begin(), base_shape_.end(), dst);

            const float* id = identity_coeffs.data() + b * kMhrShapeCoeffCount;
            for (std::size_t i = 0; i < kMhrShapeCoeffCount; ++i)
            {
                const float coeff = id[i];
                if (coeff == 0.0f)
                    continue;
                const float* basis = shape_vectors_.data() + i * v3;
                for (std::size_t k = 0; k < v3; ++k)
                    dst[k] += coeff * basis[k];
            }

            const float* expr = face_expression_coeffs.data() + b * kMhrFaceCoeffCount;
            for (std::size_t i = 0; i < kMhrFaceCoeffCount; ++i)
            {
                const float coeff = expr[i];
                if (coeff == 0.0f)
                    continue;
                const float* basis = face_vectors_.data() + i * v3;
                for (std::size_t k = 0; k < v3; ++k)
                    dst[k] += coeff * basis[k];
            }
        }

        const std::size_t jp_rows = kMhrJointCount * 7;
        std::vector<float> joint_parameters(batch * jp_rows, 0.0f);
        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* params = model_parameters.data() + b * kMhrModelParamCount;
            float* jp = joint_parameters.data() + b * jp_rows;

            for (std::size_t r = 0; r < jp_rows; ++r)
            {
                const float* row =
                    parameter_transform_.data() + r * kMhrParameterColumnCount;
                float sum = 0.0f;
                for (std::size_t c = 0; c < kMhrModelParamCount; ++c)
                    sum += params[c] * row[c];
                jp[r] = sum;
            }
        }

        if (apply_correctives)
        {
            const auto correctives = evaluate_pose_correctives(batch, joint_parameters);
            for (std::size_t i = 0; i < unposed.size(); ++i)
                unposed[i] += correctives[i];
        }

        MhrOutput out;
        out.batch_size = batch;
        out.joint_coords.resize(batch * kMhrJointCount * 3);
        out.joint_quaternions.resize(batch * kMhrJointCount * 4);
        out.joint_scales.resize(batch * kMhrJointCount);
        out.vertices.assign(batch * v3, 0.0f);
        out.skeleton.resize(batch * kMhrJointCount * 8);

        constexpr float kLn2 = 0.6931471824645996f;

        // Skin-pose scratch: fully rewritten for every batch element, so it
        // is allocated once per call instead of once per element.
        std::vector<float> skin_scale(kMhrJointCount);
        std::vector<std::array<float, 4>> skin_rot(kMhrJointCount);
        std::vector<std::array<float, 3>> skin_trans(kMhrJointCount);

        for (std::size_t b = 0; b < batch; ++b)
        {
            const float* jp = joint_parameters.data() + b * jp_rows;
            float* tg = out.joint_coords.data() + b * kMhrJointCount * 3;
            float* rg = out.joint_quaternions.data() + b * kMhrJointCount * 4;
            float* sg = out.joint_scales.data() + b * kMhrJointCount;

            for (std::size_t j = 0; j < kMhrJointCount; ++j)
            {
                const std::array<float, 3> t_local{
                    joint_offsets_[j * 3 + 0] + jp[j * 7 + 0],
                    joint_offsets_[j * 3 + 1] + jp[j * 7 + 1],
                    joint_offsets_[j * 3 + 2] + jp[j * 7 + 2]
                };

                const std::array<float, 4> pre{
                    joint_prerotations_[j * 4 + 0],
                    joint_prerotations_[j * 4 + 1],
                    joint_prerotations_[j * 4 + 2],
                    joint_prerotations_[j * 4 + 3]
                };
                const auto r_local = quat_mul(
                    pre, euler_xyz_to_quat(jp[j * 7 + 3], jp[j * 7 + 4], jp[j * 7 + 5])
                );
                const float s_local = std::exp(jp[j * 7 + 6] * kLn2);

                const std::int32_t parent = joint_parents_[j];
                if (parent < 0)
                {
                    tg[j * 3 + 0] = t_local[0];
                    tg[j * 3 + 1] = t_local[1];
                    tg[j * 3 + 2] = t_local[2];

                    rg[j * 4 + 0] = r_local[0];
                    rg[j * 4 + 1] = r_local[1];
                    rg[j * 4 + 2] = r_local[2];
                    rg[j * 4 + 3] = r_local[3];

                    sg[j] = s_local;
                }
                else
                {
                    const std::size_t p = static_cast<std::size_t>(parent);
                    const float sp = sg[p];
                    const std::array<float, 4> rp{
                        rg[p * 4 + 0], rg[p * 4 + 1], rg[p * 4 + 2], rg[p * 4 + 3]
                    };

                    sg[j] = sp * s_local;
                    const auto r_glob = quat_mul(rp, r_local);
                    rg[j * 4 + 0] = r_glob[0];
                    rg[j * 4 + 1] = r_glob[1];
                    rg[j * 4 + 2] = r_glob[2];
                    rg[j * 4 + 3] = r_glob[3];

                    const auto rot_t = quat_rotate(rp, t_local);
                    tg[j * 3 + 0] = tg[p * 3 + 0] + sp * rot_t[0];
                    tg[j * 3 + 1] = tg[p * 3 + 1] + sp * rot_t[1];
                    tg[j * 3 + 2] = tg[p * 3 + 2] + sp * rot_t[2];
                }
            }

            for (std::size_t j = 0; j < kMhrJointCount; ++j)
            {
                const float* ib = inverse_bind_pose_.data() + j * 8;
                const std::array<float, 4> r_glob{
                    rg[j * 4 + 0], rg[j * 4 + 1], rg[j * 4 + 2], rg[j * 4 + 3]
                };
                const std::array<float, 4> ib_q{ib[3], ib[4], ib[5], ib[6]};
                const std::array<float, 3> ib_t{ib[0], ib[1], ib[2]};

                skin_scale[j] = sg[j] * ib[7];
                skin_rot[j] = quat_mul(r_glob, ib_q);
                const auto rot_ib = quat_rotate(r_glob, ib_t);
                skin_trans[j] = {
                    tg[j * 3 + 0] + sg[j] * rot_ib[0],
                    tg[j * 3 + 1] + sg[j] * rot_ib[1],
                    tg[j * 3 + 2] + sg[j] * rot_ib[2]
                };
            }

            const float* unp = unposed.data() + b * v3;
            float* verts = out.vertices.data() + b * v3;

            for (std::size_t s = 0; s < kMhrSkinEntryCount; ++s)
            {
                const std::size_t j = static_cast<std::size_t>(skin_joint_indices_[s]);
                const std::size_t v = static_cast<std::size_t>(skin_vertex_indices_[s]);
                const float w = skin_weights_[s];

                const std::array<float, 3> pt{
                    unp[v * 3 + 0], unp[v * 3 + 1], unp[v * 3 + 2]
                };
                const auto rot_pt = quat_rotate(skin_rot[j], pt);
                const float sc = skin_scale[j];
                const auto& tr = skin_trans[j];

                verts[v * 3 + 0] += w * (tr[0] + sc * rot_pt[0]);
                verts[v * 3 + 1] += w * (tr[1] + sc * rot_pt[1]);
                verts[v * 3 + 2] += w * (tr[2] + sc * rot_pt[2]);
            }

            float* sk = out.skeleton.data() + b * kMhrJointCount * 8;
            for (std::size_t j = 0; j < kMhrJointCount; ++j)
            {
                sk[j * 8 + 0] = tg[j * 3 + 0];
                sk[j * 8 + 1] = tg[j * 3 + 1];
                sk[j * 8 + 2] = tg[j * 3 + 2];
                sk[j * 8 + 3] = rg[j * 4 + 0];
                sk[j * 8 + 4] = rg[j * 4 + 1];
                sk[j * 8 + 5] = rg[j * 4 + 2];
                sk[j * 8 + 6] = rg[j * 4 + 3];
                sk[j * 8 + 7] = sg[j];
            }
        }

        out.keypoints = extract_keypoints(batch, out.vertices, out.joint_coords);
        out.joint_rotations = quaternion_xyzw_to_matrix(out.joint_quaternions);

        ensure_all_finite(out.vertices, "MHR vertices");
        ensure_all_finite(out.skeleton, "MHR skeleton");
        ensure_all_finite(out.keypoints, "MHR keypoints");
        ensure_all_finite(out.joint_rotations, "MHR joint rotations");

        return out;
    }

    void export_mhr_obj(
        const std::filesystem::path& obj_path,
        std::span<const float> camera_vertices,
        std::span<const float> camera_joint_coords,
        std::span<const std::int32_t> joint_parents
    )
    {
        if (camera_vertices.size() != kMhrVertexCount * 3)
            throw std::runtime_error("export_mhr_obj expects 18439 * 3 vertices");
        if (camera_joint_coords.size() != kMhrJointCount * 3)
            throw std::runtime_error("export_mhr_obj expects 127 * 3 joint_coords");
        if (joint_parents.size() != kMhrJointCount)
            throw std::runtime_error("export_mhr_obj expects 127 joint_parents");

        std::ofstream out(obj_path);
        if (!out)
            throw std::runtime_error("Cannot open OBJ path: " + obj_path.string());

        out << "# SAM 3D Body raw MHR output (default-rig Z-up metres)\n";
        out << "o mhr_vertices\n";
        for (std::size_t v = 0; v < kMhrVertexCount; ++v)
        {
            const float x = camera_vertices[v * 3 + 0];
            const float y = -camera_vertices[v * 3 + 2];
            const float z = -camera_vertices[v * 3 + 1];
            out << "v " << x << " " << y << " " << z << "\n";
        }

        out << "o mhr_skeleton\n";
        for (std::size_t j = 0; j < kMhrJointCount; ++j)
        {
            const float x = camera_joint_coords[j * 3 + 0];
            const float y = -camera_joint_coords[j * 3 + 2];
            const float z = -camera_joint_coords[j * 3 + 1];
            out << "v " << x << " " << y << " " << z << "\n";
        }

        for (std::size_t j = 0; j < kMhrJointCount; ++j)
        {
            const std::int32_t p = joint_parents[j];
            if (p >= 0 && static_cast<std::size_t>(p) < kMhrJointCount)
            {
                const std::size_t idx_p = kMhrVertexCount + static_cast<std::size_t>(p) + 1;
                const std::size_t idx_j = kMhrVertexCount + j + 1;
                out << "l " << idx_p << " " << idx_j << "\n";
            }
        }
        if (!out)
            throw std::runtime_error("Failed writing OBJ file: " + obj_path.string());
    }

    void export_mhr_scene_obj(
        const std::filesystem::path& obj_path,
        std::size_t batch_size,
        std::span<const float> camera_vertices,
        std::span<const float> camera_joint_coords,
        std::span<const float> pred_cam_t,
        std::span<const std::int32_t> joint_parents
    )
    {
        if (batch_size == 0)
            throw std::runtime_error("export_mhr_scene_obj requires batch_size >= 1");
        if (batch_size == 1)
        {
            export_mhr_obj(obj_path, camera_vertices, camera_joint_coords, joint_parents);
            return;
        }
        if (camera_vertices.size() != batch_size * kMhrVertexCount * 3)
            throw std::runtime_error("export_mhr_scene_obj vertices size mismatch");
        if (camera_joint_coords.size() != batch_size * kMhrJointCount * 3)
            throw std::runtime_error("export_mhr_scene_obj joint_coords size mismatch");
        if (pred_cam_t.size() != batch_size * 3)
            throw std::runtime_error("export_mhr_scene_obj pred_cam_t size mismatch");
        if (joint_parents.size() != kMhrJointCount)
            throw std::runtime_error("export_mhr_scene_obj expects 127 joint_parents");

        std::ofstream out(obj_path);
        if (!out)
            throw std::runtime_error("Cannot open OBJ path: " + obj_path.string());

        out << "# SAM 3D Body multi-person MHR output (default-rig Z-up metres)\n";

        const float ref_tx = pred_cam_t[0];
        const float ref_ty = pred_cam_t[1];
        const float ref_tz = pred_cam_t[2];

        for (std::size_t b = 0; b < batch_size; ++b)
        {
            const float dx = pred_cam_t[b * 3 + 0] - ref_tx;
            const float dy = pred_cam_t[b * 3 + 1] - ref_ty;
            const float dz = pred_cam_t[b * 3 + 2] - ref_tz;
            const std::size_t base_idx = b * (kMhrVertexCount + kMhrJointCount);

            out << "o person" << b << "_vertices\n";
            const float* vb = camera_vertices.data() + b * kMhrVertexCount * 3;
            for (std::size_t v = 0; v < kMhrVertexCount; ++v)
            {
                const float x = vb[v * 3 + 0] + dx;
                const float y = -(vb[v * 3 + 2] + dz);
                const float z = -(vb[v * 3 + 1] + dy);
                out << "v " << x << " " << y << " " << z << "\n";
            }

            out << "o person" << b << "_skeleton\n";
            const float* jb = camera_joint_coords.data() + b * kMhrJointCount * 3;
            for (std::size_t j = 0; j < kMhrJointCount; ++j)
            {
                const float x = jb[j * 3 + 0] + dx;
                const float y = -(jb[j * 3 + 2] + dz);
                const float z = -(jb[j * 3 + 1] + dy);
                out << "v " << x << " " << y << " " << z << "\n";
            }

            for (std::size_t j = 0; j < kMhrJointCount; ++j)
            {
                const std::int32_t p = joint_parents[j];
                if (p >= 0 && static_cast<std::size_t>(p) < kMhrJointCount)
                {
                    const std::size_t idx_p = base_idx + kMhrVertexCount + static_cast<std::size_t>(p) + 1;
                    const std::size_t idx_j = base_idx + kMhrVertexCount + j + 1;
                    out << "l " << idx_p << " " << idx_j << "\n";
                }
            }
        }
        if (!out)
            throw std::runtime_error("Failed writing multi-person OBJ: " + obj_path.string());
    }
}
