package com.cod7001.accelerate.camera

data class RawFrame(
    val yPlane: ByteArray,
    val yStride: Int,
    val uPlane: ByteArray,
    val uStride: Int,
    val vPlane: ByteArray,
    val vStride: Int,
    val uvPixelStride: Int,
    val width: Int,
    val height: Int,
    val rotationDegrees: Int,
    val captureTimeNs: Long
) {
    override fun equals(other: Any?): Boolean = this === other
    override fun hashCode(): Int = System.identityHashCode(this)
}