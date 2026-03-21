cmake_minimum_required(VERSION 3.22.1)
project("accelerate_native" LANGUAGES C)

# ── Native SIMD processing library ────────────────────────
# Contains ARM NEON-optimized:
#   1. YUV420 → ARGB conversion
#   2. Grayscale (BT.601 luminance)
#   3. Sobel 3×3 edge detection
#   4. JNI bridge for Kotlin

add_library(accelerate_native SHARED
    neon_processing.c
    jni_bridge.c
)

# Enable NEON for arm64 (always available on ARMv8-A)
# For armeabi-v7a, NEON is optional but almost universal post-2015
if(CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a")
    target_compile_options(accelerate_native PRIVATE -O3 -ftree-vectorize)
elseif(CMAKE_ANDROID_ARCH_ABI STREQUAL "armeabi-v7a")
    target_compile_options(accelerate_native PRIVATE -O3 -mfpu=neon -ftree-vectorize)
else()
    # x86/x86_64 emulator fallback — SSE path or scalar
    target_compile_options(accelerate_native PRIVATE -O3 -msse4.1)
endif()

find_library(log-lib log)
find_library(jnigraphics-lib jnigraphics)

target_link_libraries(accelerate_native
    ${log-lib}
    ${jnigraphics-lib}
)
