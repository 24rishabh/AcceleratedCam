package com.cod7001.accelerate.processing


object KernelConfig {
    enum class Kernel(val displayName: String) {
        LIGHT("Sobel"),
        HEAVY("Blur + Sobel + Threshold")
    }

    @Volatile
    var activeKernel: Kernel = Kernel.LIGHT
}
