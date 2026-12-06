cmake_minimum_required(VERSION 3.24)
project(light_llama_mmq LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_ARCHITECTURES gfx1201 CACHE STRING "Oracle GPU target")

set(MMQ_SOURCES
    src/light_llama_mmq.cu
    upstream/src/quantize.cu
    upstream/src/template-instances/mmq-instance-q4_k.cu
    upstream/src/template-instances/mmq-instance-q5_k.cu
    upstream/src/template-instances/mmq-instance-q6_k.cu
    upstream/src/template-instances/mmq-instance-q8_0.cu
    upstream/src/template-instances/mmq-instance-iq4_nl.cu
    upstream/src/template-instances/mmq-instance-iq4_xs.cu)

set_source_files_properties(${MMQ_SOURCES} PROPERTIES LANGUAGE HIP)
add_library(light_llama_mmq STATIC ${MMQ_SOURCES})
target_include_directories(light_llama_mmq PUBLIC include PRIVATE upstream/include upstream/src ../include)
target_compile_definitions(light_llama_mmq PRIVATE
    GGML_USE_HIP=1 GGML_HIP_NO_VMM=1 __HIP_PLATFORM_AMD__=1
    GGML_CUDA_DMMV_X=32 GGML_CUDA_MMV_Y=1 NDEBUG=1)
target_compile_options(light_llama_mmq PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3>)

add_executable(light_mmq_layout_test tests/layout_test.cpp)
target_link_libraries(light_mmq_layout_test PRIVATE light_llama_mmq)
enable_testing()
add_test(NAME light_mmq_layout COMMAND light_mmq_layout_test)
