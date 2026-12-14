cmake_minimum_required(VERSION 3.25)

project(sam3d_blender
    VERSION 0.1.0
    DESCRIPTION "Self-contained SAM 3D Body + Face pose engine for Blender"
    LANGUAGES CXX
)

# Keep the engine and its tests warning-clean.  The tests are compiled with
# the same flags, so a regression fails CI before it reaches a release.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra)
endif()

# The packaged Blender extension ships sam3d-cli next to its shared libraries
# in sam3d_blender/bin/, so that binary has to find them through $ORIGIN
# instead of through the absolute Pixi environment path CMake would bake in.
# A separate build tree (build-portable) is used for packaging; the regular
# build/ and build-cuda/ trees keep the absolute RPATH so they keep running
# straight from the checkout.
option(SAM3D_PORTABLE "Emit a $ORIGIN RPATH (packaging build only)" OFF)
if(SAM3D_PORTABLE)
    set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
endif()

# Keep CMake strictly inside the Pixi environment (never touch host system libs)
if(DEFINED ENV{CONDA_PREFIX})
    if(WIN32)
        set(_pixi_prefixes "$ENV{CONDA_PREFIX}/Library;$ENV{CONDA_PREFIX}")
        set(_pixi_bins "$ENV{CONDA_PREFIX}/Library/bin;$ENV{CONDA_PREFIX}/Scripts;$ENV{CONDA_PREFIX}")
    else()
        set(_pixi_prefixes "$ENV{CONDA_PREFIX}")
        set(_pixi_bins "$ENV{CONDA_PREFIX}/bin")
    endif()
    set(CMAKE_PREFIX_PATH "${_pixi_prefixes}" CACHE PATH "" FORCE)
    set(CMAKE_PROGRAM_PATH "${_pixi_bins}" CACHE PATH "" FORCE)
    set(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH OFF)
    set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH OFF)
    set(CMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH OFF)
    set(CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY OFF)
    set(CMAKE_FIND_USE_CMAKE_PACKAGE_REGISTRY OFF)

    if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
        set(CMAKE_INSTALL_PREFIX "$ENV{CONDA_PREFIX}" CACHE PATH "" FORCE)
    endif()
endif()

find_package(onnxruntime CONFIG REQUIRED)
get_target_property(_ort_inc onnxruntime::onnxruntime INTERFACE_INCLUDE_DIRECTORIES)
if(_ort_inc)
    foreach(_dir IN LISTS _ort_inc)
        if(EXISTS "${_dir}/core/session/onnxruntime_cxx_api.h" AND NOT EXISTS "${_dir}/onnxruntime_cxx_api.h")
            target_include_directories(onnxruntime::onnxruntime SYSTEM INTERFACE "${_dir}/core/session")
        endif()
    endforeach()
endif()
find_package(nlohmann_json CONFIG REQUIRED)
find_package(OpenSSL CONFIG REQUIRED COMPONENTS Crypto)

add_library(sam3d_core STATIC
    engine/src/inference/ort_backend.cpp
    engine/src/inference/image_io.cpp
    engine/src/inference/crop_batch.cpp
    engine/src/inference/person_detector.cpp
    engine/src/sam3d/model_manifest.cpp
    engine/src/sam3d/file_integrity.cpp
    engine/src/sam3d/rotations.cpp
    engine/src/sam3d/mhr_runtime.cpp
    engine/src/sam3d/mhr_params.cpp
    engine/src/sam3d/body_runner.cpp
    engine/src/face/face_resample.cpp
    engine/src/face/face_detector.cpp
    engine/src/face/face_landmarker.cpp
    engine/src/face/face_pipeline.cpp
    engine/src/retargeting/default_rig/default_rig_retargeter.cpp
)
target_include_directories(sam3d_core PUBLIC engine/src)
target_include_directories(sam3d_core SYSTEM PRIVATE third_party/stb)
target_compile_features(sam3d_core PUBLIC cxx_std_20)
set_target_properties(sam3d_core PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(sam3d_core PUBLIC
    onnxruntime::onnxruntime
    nlohmann_json::nlohmann_json
    OpenSSL::Crypto
)

add_executable(sam3d-cli
    engine/src/app/main.cpp
    engine/src/app/cli_options.cpp
    engine/src/app/commands.cpp
)
target_compile_features(sam3d-cli PRIVATE cxx_std_20)
set_target_properties(sam3d-cli PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(sam3d-cli PRIVATE sam3d_core)

# `cmake --install` puts the engine into <prefix>/bin; tools/package_extension.py
# copies the binary (and its libraries) into the extension instead.
install(TARGETS sam3d-cli RUNTIME DESTINATION bin)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME cli_baseline COMMAND sam3d-cli)

    add_executable(ort_backend_test engine/tests/inference/ort_backend_test.cpp)
    target_link_libraries(ort_backend_test PRIVATE sam3d_core)
    add_test(
        NAME ort_backend
        COMMAND ort_backend_test ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/assets/add.onnx
    )

    add_executable(image_io_test engine/tests/inference/image_io_test.cpp)
    target_link_libraries(image_io_test PRIVATE sam3d_core)
    add_test(
        NAME image_io
        COMMAND image_io_test ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/assets/pixel_1x1.png
    )

    add_executable(crop_batch_test engine/tests/inference/crop_batch_test.cpp)
    target_link_libraries(crop_batch_test PRIVATE sam3d_core)
    add_test(NAME crop_batch COMMAND crop_batch_test)

    add_executable(person_detector_test engine/tests/inference/person_detector_test.cpp)
    target_link_libraries(person_detector_test PRIVATE sam3d_core)
    add_test(NAME person_detector COMMAND person_detector_test)

    add_executable(model_manifest_test engine/tests/sam3d/model_manifest_test.cpp)
    target_link_libraries(model_manifest_test PRIVATE sam3d_core)
    add_test(NAME model_manifest COMMAND model_manifest_test)

    add_executable(file_integrity_test engine/tests/sam3d/file_integrity_test.cpp)
    target_link_libraries(file_integrity_test PRIVATE sam3d_core)
    add_test(
        NAME file_integrity
        COMMAND file_integrity_test ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/assets/hash_sample.txt
    )

    add_executable(rotations_test engine/tests/sam3d/rotations_test.cpp)
    target_link_libraries(rotations_test PRIVATE sam3d_core)
    add_test(NAME rotations COMMAND rotations_test)

    add_executable(mhr_runtime_test engine/tests/sam3d/mhr_runtime_test.cpp)
    target_link_libraries(mhr_runtime_test PRIVATE sam3d_core)
    add_test(NAME mhr_runtime COMMAND mhr_runtime_test)

    add_executable(mhr_params_test engine/tests/sam3d/mhr_params_test.cpp)
    target_link_libraries(mhr_params_test PRIVATE sam3d_core)
    add_test(NAME mhr_params COMMAND mhr_params_test)

    add_executable(mhr_fast_keypoints_test engine/tests/sam3d/mhr_fast_keypoints_test.cpp)
    target_link_libraries(mhr_fast_keypoints_test PRIVATE sam3d_core)
    add_test(NAME mhr_fast_keypoints COMMAND mhr_fast_keypoints_test)

    add_executable(mhr70_skeleton_test engine/tests/sam3d/mhr70_skeleton_test.cpp)
    target_link_libraries(mhr70_skeleton_test PRIVATE sam3d_core)
    add_test(NAME mhr70_skeleton COMMAND mhr70_skeleton_test)

    add_executable(body_runner_test engine/tests/sam3d/body_runner_test.cpp)
    target_link_libraries(body_runner_test PRIVATE sam3d_core)
    add_test(NAME body_runner COMMAND body_runner_test)

    # Multi-iteration benchmark for the persistent-worker work: times the
    # cold-load phases and runs N consecutive inferences in one process.
    # Not registered with ctest (it needs the full model bundle and is slow).
    add_executable(body_runner_bench engine/tests/sam3d/body_runner_bench.cpp)
    target_link_libraries(body_runner_bench PRIVATE sam3d_core)

    add_executable(face_detector_test engine/tests/face/face_detector_test.cpp)
    target_link_libraries(face_detector_test PRIVATE sam3d_core)
    add_test(NAME face_detector COMMAND face_detector_test)

    add_executable(face_pipeline_test engine/tests/face/face_pipeline_test.cpp)
    target_link_libraries(face_pipeline_test PRIVATE sam3d_core)
    add_test(
        NAME face_pipeline
        COMMAND face_pipeline_test
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/assets/portrait.jpg
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/assets/face_golden.txt
            ${CMAKE_CURRENT_SOURCE_DIR}/models/face-landmarker
    )

    add_test(
        NAME cli_face
        COMMAND sam3d-cli --face
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/assets/portrait.jpg
            --face-models ${CMAKE_CURRENT_SOURCE_DIR}/models/face-landmarker
    )
    set_tests_properties(cli_face PROPERTIES
        PASS_REGULAR_EXPRESSION "\"mouthSmileLeft\""
    )

    add_executable(default_rig_retarget_test engine/tests/retargeting/default_rig_retarget_test.cpp)
    target_link_libraries(default_rig_retarget_test PRIVATE sam3d_core)
    add_test(
        NAME default_rig_retarget
        COMMAND default_rig_retarget_test
            ${CMAKE_CURRENT_SOURCE_DIR}/models/sam3d-body-vith/metadata/manifest.json
    )

    add_test(
        NAME cli_face_out
        COMMAND sam3d-cli --face
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/assets/portrait.jpg
            --face-models ${CMAKE_CURRENT_SOURCE_DIR}/models/face-landmarker
            --out ${CMAKE_CURRENT_BINARY_DIR}/cli_face_output.json
    )

    # The face manifest hashes must be enforced by the one-shot command: a
    # tampered digest is rejected, while --no-verify loads the same files.
    add_test(
        NAME face_integrity
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/app/test_face_integrity.py
            $<TARGET_FILE:sam3d-cli>
            ${CMAKE_CURRENT_SOURCE_DIR}/models/face-landmarker
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/assets/portrait.jpg
    )
    set_tests_properties(face_integrity PROPERTIES SKIP_RETURN_CODE 77)

    # The SAM 3D Body bundle is a large optional download; the CLI reports
    # "missing bundle" with exit code 77 so that ctest can skip the test.
    add_test(
        NAME cli_infer
        COMMAND sam3d-cli --infer
            ${CMAKE_CURRENT_SOURCE_DIR}/models/sam3d-body-vith/weights
            ${CMAKE_CURRENT_SOURCE_DIR}/models/sam3d-body-vith/metadata/manifest.json
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/assets/portrait.jpg
            --face
            --face-models ${CMAKE_CURRENT_SOURCE_DIR}/models/face-landmarker
            --out ${CMAKE_CURRENT_BINARY_DIR}/cli_infer_output.json
    )
    set_tests_properties(cli_infer PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME cli_verify
        COMMAND sam3d-cli --verify
            ${CMAKE_CURRENT_SOURCE_DIR}/models/sam3d-body-vith/weights
            ${CMAKE_CURRENT_SOURCE_DIR}/models/sam3d-body-vith/metadata/manifest.json
    )
    set_tests_properties(cli_verify PROPERTIES SKIP_RETURN_CODE 77)

    add_test(NAME cli_usage COMMAND sam3d-cli --help)

    # Persistent worker protocol: ready -> ping -> infer -> malformed
    # line -> failing infer -> infer (base64) -> shutdown over JSON lines
    # on stdin/stdout.  Skips (77) when the optional model bundle is not
    # downloaded.
    add_test(
        NAME worker_protocol
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/app/test_worker_protocol.py
            $<TARGET_FILE:sam3d-cli>
            ${CMAKE_CURRENT_SOURCE_DIR}/models/sam3d-body-vith/weights
            ${CMAKE_CURRENT_SOURCE_DIR}/models/sam3d-body-vith/metadata/manifest.json
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/assets/portrait.jpg
            ${CMAKE_CURRENT_SOURCE_DIR}/models/face-landmarker
    )
    set_tests_properties(worker_protocol PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 900
    )

    # The Blender extension logic that does not need bpy (rig presets, the
    # blendshape alias table) is covered by a plain Python test.
    add_test(
        NAME extension_logic
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/addon/tests/test_extension_logic.py
    )

    # The packaged zip (dist/) is checked end-to-end: the bundled engine must
    # run in a pristine environment and answer a worker ping.  Skips (77)
    # when no package has been built yet.
    add_test(
        NAME packaged_extension
        COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/addon/tests/test_packaged_extension.py
    )
    set_tests_properties(packaged_extension PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 600
    )

    # The Blender integration test needs a Blender binary; it is skipped when
    # none is installed.  The usual system paths are searched explicitly
    # because the sandboxed CMake configuration hides them.
    set(_blender_hints)
    if(DEFINED ENV{BLENDER_EXECUTABLE})
        list(APPEND _blender_hints "$ENV{BLENDER_EXECUTABLE}")
    endif()
    find_program(
        BLENDER_EXECUTABLE
        NAMES blender
        PATHS /usr/bin /usr/local/bin /snap/bin /opt/blender
        HINTS ${_blender_hints}
    )
    if(BLENDER_EXECUTABLE)
        add_test(
            NAME blender_integration
            COMMAND ${BLENDER_EXECUTABLE} --background --factory-startup
                --python ${CMAKE_CURRENT_SOURCE_DIR}/addon/tests/test_blender_integration.py
        )
        set_tests_properties(blender_integration PROPERTIES
            PASS_REGULAR_EXPRESSION "Blender integration test passed"
        )
    endif()
endif()
