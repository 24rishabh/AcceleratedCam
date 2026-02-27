package com.accel.cam.processing

enum class ExecMode(val id: Int, val label: String, val color: Int) {
    BASELINE(0, "BASELINE", 0xFF_78_90_9C.toInt()),
    SIMD    (1, "SIMD",     0xFF_2E_7D_32.toInt()),
    GPU     (2, "GPU",      0xFF_E6_51_00.toInt()),
    HYBRID  (3, "HYBRID",   0xFF_6A_1B_9A.toInt());

    companion object {
        fun fromId(id: Int): ExecMode = values().firstOrNull { it.id == id } ?: BASELINE
    }
}