package com.cod7001.accelerate.processing


enum class ExecutionMode(val displayName: String) {
    BASELINE("Baseline (Scalar CPU)"),
    SIMD("SIMD (Vectorized CPU)"),
    GPU("GPU (OpenGL ES Compute)"),
    HYBRID("Hybrid (SIMD + GPU)");
}
