#include "face/face_constants.hpp"
#include "face/face_pipeline.hpp"
#include "inference/image_io.hpp"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    struct Golden
    {
        std::vector<float> landmarks;   // 478 * 3
        std::vector<float> blendshapes; // 52
    };

    Golden load_golden(const std::filesystem::path& path)
    {
        std::ifstream file(path);
        if (!file)
            throw std::runtime_error("Cannot open golden file: " + path.string());

        Golden golden;
        std::string line;

        while (std::getline(file, line))
        {
            if (line.empty() || line[0] == '#')
                continue;

            std::istringstream stream(line);
            std::string key;
            stream >> key;

            if (key == "landmarks")
            {
                std::size_t count = 0;
                stream >> count;
                if (count != face::kFaceLandmarkCount)
                    throw std::runtime_error("Unexpected landmark count in golden file");

                for (std::size_t i = 0; i < count; ++i)
                {
                    std::string value_line;
                    if (!std::getline(file, value_line))
                        throw std::runtime_error("Golden file truncated in landmarks");

                    std::istringstream values(value_line);
                    float x = 0.0f;
                    float y = 0.0f;
                    float z = 0.0f;
                    values >> x >> y >> z;
                    golden.landmarks.push_back(x);
                    golden.landmarks.push_back(y);
                    golden.landmarks.push_back(z);
                }
            }
            else if (key == "blendshapes")
            {
                std::size_t count = 0;
                stream >> count;
                if (count != face::kBlendshapeCount)
                    throw std::runtime_error("Unexpected blendshape count in golden file");

                for (std::size_t i = 0; i < count; ++i)
                {
                    std::string value_line;
                    if (!std::getline(file, value_line))
                        throw std::runtime_error("Golden file truncated in blendshapes");

                    std::istringstream values(value_line);
                    float value = 0.0f;
                    values >> value;
                    golden.blendshapes.push_back(value);
                }
            }
        }

        if (golden.landmarks.size() != face::kFaceLandmarkCount * 3)
            throw std::runtime_error("Golden file is missing landmarks");
        if (golden.blendshapes.size() != face::kBlendshapeCount)
            throw std::runtime_error("Golden file is missing blendshapes");

        return golden;
    }
}

int main(int argc, char** argv)
{
    try
    {
        if (argc < 4)
        {
            std::cerr << "usage: face_pipeline_test <portrait.jpg> <golden.txt> <model-dir>"
                      << std::endl;
            return 2;
        }

        const std::filesystem::path image_path = argv[1];
        const std::filesystem::path golden_path = argv[2];
        const std::filesystem::path model_dir = argv[3];

        const Golden golden = load_golden(golden_path);

        const inference::RgbImage image = inference::load_image(image_path);
        if (image.width == 0 || image.height == 0)
            throw std::runtime_error("Failed to load the test portrait");

        const face::FacePipeline pipeline = face::FacePipeline::load(model_dir);

        const auto results = pipeline.process(image.pixels, image.height, image.width);
        if (results.size() != 1)
            throw std::runtime_error("Expected exactly one detected face");

        const face::FaceResult& result = results[0];

        if (result.detection.score < 0.5f)
            throw std::runtime_error("Face detection confidence is too low");
        if (result.presence < 0.5f)
            throw std::runtime_error("Face presence probability is too low");

        // Landmarks must match the official MediaPipe output.
        double max_xy_error = 0.0;
        double max_z_error = 0.0;
        for (std::size_t i = 0; i < face::kFaceLandmarkCount; ++i)
        {
            const double dx = static_cast<double>(result.landmarks[i * 3 + 0]) -
                static_cast<double>(golden.landmarks[i * 3 + 0]);
            const double dy = static_cast<double>(result.landmarks[i * 3 + 1]) -
                static_cast<double>(golden.landmarks[i * 3 + 1]);
            const double dz = static_cast<double>(result.landmarks[i * 3 + 2]) -
                static_cast<double>(golden.landmarks[i * 3 + 2]);

            max_xy_error = std::max(max_xy_error, std::sqrt(dx * dx + dy * dy));
            max_z_error = std::max(max_z_error, std::fabs(dz));
        }

        if (max_xy_error > 1.0)
        {
            std::cerr << "Landmark error " << max_xy_error << " px exceeds the 1 px budget"
                      << std::endl;
            return 1;
        }

        if (max_z_error > 1.0)
        {
            std::cerr << "Landmark depth error " << max_z_error << " exceeds the 1 unit budget"
                      << std::endl;
            return 1;
        }

        double max_blendshape_error = 0.0;
        std::size_t worst_index = 0;
        for (std::size_t i = 0; i < face::kBlendshapeCount; ++i)
        {
            const double error = std::fabs(
                static_cast<double>(result.blendshapes[i]) -
                static_cast<double>(golden.blendshapes[i])
            );
            if (error > max_blendshape_error)
            {
                max_blendshape_error = error;
                worst_index = i;
            }
        }

        if (max_blendshape_error > 0.02)
        {
            std::cerr << "Blendshape error " << max_blendshape_error << " on "
                      << face::kBlendshapeNames[worst_index]
                      << " exceeds the 0.02 budget" << std::endl;
            return 1;
        }

        std::cout << "FacePipeline test passed: landmark max error " << max_xy_error
                  << " px, blendshape max error " << max_blendshape_error << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FacePipeline test failed: " << error.what() << std::endl;
        return 1;
    }
}
