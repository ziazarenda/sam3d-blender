#include "app/cli_options.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>

namespace app
{
    namespace
    {
        inference::ExecutionProvider parse_provider(const std::string& name)
        {
            if (name == "cpu")
                return inference::ExecutionProvider::CPU;
            if (name == "cuda")
                return inference::ExecutionProvider::CUDA;
            if (name == "directml")
                return inference::ExecutionProvider::DirectML;
            if (name == "coreml")
                return inference::ExecutionProvider::CoreML;
            if (name == "rocm")
                return inference::ExecutionProvider::ROCm;
            throw std::runtime_error("Unknown execution provider: " + name);
        }
    }

    void print_usage()
    {
        std::cout
            << "sam3d-cli | SAM 3D Body + MediaPipe face engine\n"
            << "\n"
            << "commands:\n"
            << "  --providers\n"
            << "      list the available ONNX Runtime execution providers\n"
            << "\n"
            << "  --verify <bundle_root> <manifest.json> [--full]\n"
            << "      check the SHA-256 integrity of a downloaded model bundle\n"
            << "\n"
            << "  --infer <bundle_root> <manifest.json> <image> [x1 y1 x2 y2]\n"
            << "      run the SAM 3D Body model on a still image\n"
            << "\n"
            << "  --face <image>\n"
            << "      run the MediaPipe face pipeline (detection, landmarks,\n"
            << "      52 ARKit blendshapes)\n"
            << "\n"
            << "  --worker\n"
            << "      start the persistent worker: one JSON request per line\n"
            << "      on stdin produces one JSON response per line on stdout\n"
            << "      (ping / preload / infer / face / shutdown).  Models load\n"
            << "      on first use; `preload` warms the body model and `face`\n"
            << "      keeps only the MediaPipe sessions resident without ever\n"
            << "      loading the ViT-H body model.\n"
            << "      Takes the --infer model options below plus:\n"
            << "      --model-dir <dir>           model bundle (default\n"
            << "                                  models/sam3d-body-vith/weights)\n"
            << "      --manifest <file>           manifest derived from --model-dir\n"
            << "                                 when omitted\n"
            << "\n"
            << "options for --infer:\n"
            << "  --bbox <x1> <y1> <x2> <y2>   manual person box in pixels\n"
            << "  --detect                      run the YOLOX person detector first\n"
            << "  --detector <manifest.json>    detector manifest "
            << "(default models/detectors/manifest.json)\n"
            << "  --det-score <f>               detector score threshold (default 0.35)\n"
            << "  --det-nms <f>                 detector NMS threshold (default 0.45)\n"
            << "  --max-people <N>              maximum number of people (default 16)\n"
            << "  --hands                       enable the hand branch\n"
            << "  --face                        also run the face pipeline\n"
            << "  --face-models <dir>           face model directory "
            << "(default models/face-landmarker)\n"
            << "  --mask-offscreen              mask joints that leave the frame\n"
            << "  --out <file.json>             write the pose JSON\n"
            << "  --pose-out <file.json>        write the default rig pose JSON\n"
            << "  --mhr-obj <file.obj>          export the MHR mesh\n"
            << "  --provider <name>             cpu | cuda | directml | coreml | rocm\n"
            << "  --device-id <N>               execution provider device index\n"
            << "  --threads <N>                 intra-op thread count\n"
            << "  --strict-provider             fail instead of falling back to CPU\n"
            << "  --no-verify                   skip the model integrity check\n"
            << "  --profile                     print timing information\n";
    }

    Options parse_options(int argc, char** argv)
    {
        Options options;

        if (argc < 2)
            return options;

        const std::string command = argv[1];
        if (command == "--help" || command == "-h")
        {
            options.command = Command::Help;
            return options;
        }
        if (command == "--providers")
        {
            options.command = Command::Providers;
            return options;
        }
        if (command == "--verify")
        {
            options.command = Command::Verify;
        }
        else if (command == "--infer")
        {
            options.command = Command::Infer;
        }
        else if (command == "--face")
        {
            options.command = Command::Face;
        }
        else if (command == "--worker")
        {
            options.command = Command::Worker;
        }
        else
        {
            throw std::runtime_error("Unknown command: " + command);
        }

        int index = 2;

        const auto value = [&](const char* name) -> std::string
        {
            if (index >= argc)
                throw std::runtime_error(std::string("missing value for ") + name);
            return argv[index++];
        };

        const auto values = [&](const char* name, std::size_t count) -> std::vector<std::string>
        {
            if (index + static_cast<int>(count) > argc)
                throw std::runtime_error(std::string("missing values for ") + name);
            std::vector<std::string> out;
            for (std::size_t i = 0; i < count; ++i)
                out.push_back(argv[index++]);
            return out;
        };

        // Positional arguments.
        switch (options.command)
        {
        case Command::Verify:
            options.bundle_root = value("--verify");
            options.manifest_path = value("--verify");
            break;
        case Command::Infer:
            options.bundle_root = value("--infer");
            options.manifest_path = value("--infer");
            options.image_path = value("--infer");
            break;
        case Command::Face:
            options.image_path = value("--face");
            break;
        default:
            break;
        }

        // Optional positional person box for --infer.
        if (options.command == Command::Infer && index < argc)
        {
            const std::string next = argv[index];
            if (next.rfind("--", 0) != 0)
            {
                const auto box = values("person box", 4);
                for (const std::string& component : box)
                    options.bboxes.push_back(std::stof(component));
            }
        }

        // Flags.
        while (index < argc)
        {
            const std::string arg = argv[index++];

            if (arg == "--full")
            {
                options.full_bundle = true;
            }
            else if (arg == "--bbox")
            {
                const auto box = values("--bbox", 4);
                options.bboxes.clear();
                for (const std::string& component : box)
                    options.bboxes.push_back(std::stof(component));
            }
            else if (arg == "--detect")
            {
                options.use_detector = true;
            }
            else if (arg == "--detector")
            {
                options.detector_manifest = value("--detector");
            }
            else if (arg == "--det-score")
            {
                options.detector_score = std::stof(value("--det-score"));
            }
            else if (arg == "--det-nms")
            {
                options.detector_nms = std::stof(value("--det-nms"));
            }
            else if (arg == "--max-people")
            {
                options.max_people = static_cast<std::size_t>(std::stoul(value("--max-people")));
            }
            else if (arg == "--hands")
            {
                options.include_hands = true;
            }
            else if (arg == "--face")
            {
                options.run_face = true;
            }
            else if (arg == "--face-models")
            {
                options.face_models = value("--face-models");
            }
            else if (arg == "--face-min-confidence")
            {
                options.face_min_confidence = std::stof(value("--face-min-confidence"));
            }
            else if (arg == "--landmarks")
            {
                options.include_landmarks = true;
            }
            else if (arg == "--mask-offscreen")
            {
                options.mask_offscreen = true;
            }
            else if (arg == "--out")
            {
                options.out_path = value("--out");
            }
            else if (arg == "--pose-out")
            {
                options.pose_out_path = value("--pose-out");
            }
            else if (arg == "--mhr-obj")
            {
                options.mhr_obj_path = value("--mhr-obj");
            }
            else if (arg == "--model-dir")
            {
                options.bundle_root = value("--model-dir");
            }
            else if (arg == "--manifest")
            {
                options.manifest_path = value("--manifest");
            }
            else if (arg == "--provider")
            {
                options.provider = parse_provider(value("--provider"));
            }
            else if (arg == "--device-id")
            {
                options.device_id = std::stoi(value("--device-id"));
            }
            else if (arg == "--threads")
            {
                options.threads = std::stoi(value("--threads"));
                if (options.threads < 1)
                    throw std::runtime_error("--threads must be >= 1");
            }
            else if (arg == "--strict-provider")
            {
                options.strict_provider = true;
            }
            else if (arg == "--no-verify")
            {
                options.verify_integrity = false;
            }
            else if (arg == "--profile")
            {
                options.profile = true;
            }
            else
            {
                throw std::runtime_error("Unknown option: " + arg);
            }
        }

        // The worker has no positional arguments: default the bundle to the
        // standard checkout layout and derive the manifest from it.
        if (options.command == Command::Worker)
        {
            if (options.bundle_root.empty())
                options.bundle_root = "models/sam3d-body-vith/weights";

            if (options.manifest_path.empty())
            {
                const std::filesystem::path parent = options.bundle_root.parent_path();
                options.manifest_path =
                    (parent.empty() ? std::filesystem::path(".") : parent) /
                    "metadata" / "manifest.json";
            }
        }

        return options;
    }
}
