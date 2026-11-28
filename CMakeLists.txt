cmake_minimum_required(VERSION 3.25)

project(osubilstm LANGUAGES C CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_ARCHITECTURES 89)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR NOT CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "osubilstm builds with clang++ for host and CUDA code only")
endif()

set(OSU_LSTM_REFERENCE_DIR "${CMAKE_SOURCE_DIR}/../osu-lstm" CACHE PATH "osu-lstm sources used by parity tests and baselines")

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CXX_FLAGS_PROFILE "-O3 -march=native -DNDEBUG -gline-tables-only")
set(CMAKE_CUDA_FLAGS_PROFILE "-O3 -march=native -DNDEBUG -gline-tables-only")
set(CMAKE_EXE_LINKER_FLAGS_PROFILE "")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -fsanitize=address,undefined -fno-omit-frame-pointer")
set(CMAKE_CUDA_FLAGS_DEBUG "-O0 -g")
set(CMAKE_EXE_LINKER_FLAGS_DEBUG "-fsanitize=address,undefined")

add_link_options(-fuse-ld=lld)

if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "Profile")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-flto=thin>)
    add_link_options(-flto=thin)
endif()

find_package(CUDAToolkit 13.2 REQUIRED)
find_package(ZLIB REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(CURL REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil libswresample)
pkg_check_modules(URING REQUIRED IMPORTED_TARGET liburing)

set(OSUBILSTM_WARNINGS
    -Wall
    -Wextra
    -Wpedantic
    -Werror
    $<$<COMPILE_LANGUAGE:CUDA>:-Wno-unknown-cuda-version>
)

function(osubilstm_module name)
    file(GLOB sources CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/src/${name}/*.cpp"
        "${CMAKE_SOURCE_DIR}/src/${name}/*.cu")
    if(NOT sources)
        add_library(osubilstm_${name} INTERFACE)
        target_link_libraries(osubilstm_${name} INTERFACE ${ARGN})
        return()
    endif()
    add_library(osubilstm_${name} STATIC ${sources})
    target_include_directories(osubilstm_${name} PUBLIC "${CMAKE_SOURCE_DIR}/include")
    target_compile_options(osubilstm_${name} PRIVATE ${OSUBILSTM_WARNINGS})
    target_link_libraries(osubilstm_${name} PUBLIC ${ARGN})
endfunction()

add_library(osubilstm_core INTERFACE)
target_include_directories(osubilstm_core INTERFACE "${CMAKE_SOURCE_DIR}/include")

osubilstm_module(gpu osubilstm_core CUDA::cudart CUDA::cublasLt)
osubilstm_module(kernels osubilstm_gpu CUDA::cufft)
osubilstm_module(audio osubilstm_core PkgConfig::FFMPEG)
osubilstm_module(osu osubilstm_core ZLIB::ZLIB)
osubilstm_module(pack osubilstm_osu osubilstm_audio osubilstm_kernels nlohmann_json::nlohmann_json)
osubilstm_module(fetch osubilstm_core CURL::libcurl nlohmann_json::nlohmann_json)
osubilstm_module(data osubilstm_pack osubilstm_kernels PkgConfig::URING)
osubilstm_module(model osubilstm_kernels nlohmann_json::nlohmann_json)
osubilstm_module(train osubilstm_data osubilstm_model CUDA::nvml)
osubilstm_module(infer osubilstm_train)

function(osubilstm_executable name source)
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/src/${source}")
        return()
    endif()
    add_executable(${name} "${CMAKE_SOURCE_DIR}/src/${source}")
    target_compile_options(${name} PRIVATE ${OSUBILSTM_WARNINGS})
    target_link_libraries(${name} PRIVATE ${ARGN})
endfunction()

osubilstm_executable(pack_build apps/pack_build.cpp osubilstm_pack)
osubilstm_executable(train apps/train.cpp osubilstm_train)
osubilstm_executable(evaluate apps/evaluate.cpp osubilstm_train)
osubilstm_executable(generate apps/generate.cpp osubilstm_infer)
osubilstm_executable(describe apps/describe.cpp osubilstm_pack)
osubilstm_executable(fingerprint apps/fingerprint.cpp osubilstm_osu)
osubilstm_executable(dataset_build apps/dataset_build.cpp osubilstm_fetch osubilstm_pack)

file(GLOB boundary_headers CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/include/core/*.hpp"
    "${CMAKE_SOURCE_DIR}/include/gpu/*.hpp"
    "${CMAKE_SOURCE_DIR}/include/kernels/*.hpp")
set(boundary_sources "")
foreach(header ${boundary_headers})
    file(RELATIVE_PATH relative "${CMAKE_SOURCE_DIR}/include" "${header}")
    string(REPLACE "/" "_" stem "${relative}")
    set(generated "${CMAKE_BINARY_DIR}/cxx17_boundary/${stem}.cu")
    file(CONFIGURE OUTPUT "${generated}" CONTENT "#include <${relative}>\n")
    list(APPEND boundary_sources "${generated}")
endforeach()
add_library(cxx17_boundary OBJECT ${boundary_sources})
set_target_properties(cxx17_boundary PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
target_include_directories(cxx17_boundary PRIVATE "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(cxx17_boundary PRIVATE CUDA::cudart CUDA::cublasLt)
target_compile_options(cxx17_boundary PRIVATE ${OSUBILSTM_WARNINGS})

enable_testing()

find_package(Eigen3 QUIET NO_MODULE)
set(OSUBILSTM_HAS_REFERENCE OFF)
if(Eigen3_FOUND AND EXISTS "${OSU_LSTM_REFERENCE_DIR}/lib/Config.hpp")
    set(OSUBILSTM_HAS_REFERENCE ON)
    add_library(osulstm_reference STATIC
        "${OSU_LSTM_REFERENCE_DIR}/lib/model/RhythmModel.cpp"
        "${OSU_LSTM_REFERENCE_DIR}/lib/model/Loss.cpp"
        "${OSU_LSTM_REFERENCE_DIR}/lib/model/OutputHeads.cpp")
    target_include_directories(osulstm_reference SYSTEM PUBLIC "${OSU_LSTM_REFERENCE_DIR}/lib")
    target_link_libraries(osulstm_reference PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json)
    target_compile_options(osulstm_reference PRIVATE -w)
endif()

file(GLOB test_sources CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/src/tests/*.cpp"
    "${CMAKE_SOURCE_DIR}/src/tests/*.cu")
foreach(source ${test_sources})
    get_filename_component(stem "${source}" NAME_WE)
    if(stem MATCHES "^reference_" AND NOT OSUBILSTM_HAS_REFERENCE)
        continue()
    endif()
    add_executable(${stem} "${source}")
    target_compile_options(${stem} PRIVATE ${OSUBILSTM_WARNINGS})
    target_link_libraries(${stem} PRIVATE osubilstm_infer osubilstm_train osubilstm_pack osubilstm_fetch)
    if(stem MATCHES "^reference_")
        target_link_libraries(${stem} PRIVATE osulstm_reference)
        target_compile_definitions(${stem} PRIVATE "OSU_LSTM_REFERENCE_DIR=\"${OSU_LSTM_REFERENCE_DIR}\"")
    endif()
    add_test(NAME ${stem} COMMAND ${stem})
    set_tests_properties(${stem} PROPERTIES ENVIRONMENT
        "OSUBILSTM_SOURCE_DIR=${CMAKE_SOURCE_DIR};ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0" SKIP_RETURN_CODE 77)
endforeach()

file(GLOB bench_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/bench/*.cpp" "${CMAKE_SOURCE_DIR}/src/bench/*.cu")
if(bench_sources)
    add_executable(bench ${bench_sources})
    target_compile_options(bench PRIVATE ${OSUBILSTM_WARNINGS})
    target_link_libraries(bench PRIVATE osubilstm_train)
    find_path(CUDNN_INCLUDE_DIR cudnn.h)
    find_library(CUDNN_LIBRARY cudnn)
    if(CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
        target_include_directories(bench SYSTEM PRIVATE "${CUDNN_INCLUDE_DIR}")
        target_link_libraries(bench PRIVATE "${CUDNN_LIBRARY}")
    endif()
endif()
