package com.cod7001.accelerate.processing

object NeonBridge {

    init {
        System.loadLibrary("accelerate_native")
    }

    /**
     * Full YUV → Sobel pipeline in native NEON code.
     * Avoids all Bitmap intermediate objects.
     *
     * @param yPlane       raw Y plane bytes
     * @param yStride      row stride of Y plane
     * @param uPlane       raw U plane bytes
     * @param uStride      row stride of U plane
     * @param vPlane       raw V plane bytes
     * @param vStride      row stride of V plane
     * @param uvPixelStride pixel stride of U/V planes (1 = planar, 2 = interleaved)
     * @param outputPixels pre-allocated IntArray of size width*height (filled with ARGB)
     * @param width        frame width
     * @param height       frame height
     */
    @JvmStatic
    external fun processYuvSobelNeon(
        yPlane: ByteArray, yStride: Int,
        uPlane: ByteArray, uStride: Int,
        vPlane: ByteArray, vStride: Int,
        uvPixelStride: Int,
        outputPixels: IntArray,
        width: Int, height: Int
    )

    /**
     * ARGB bitmap pixels → Sobel edge detection in NEON.
     * Used as an alternative when the frame is already in ARGB format.
     */
    @JvmStatic
    external fun processBitmapSobelNeon(
        inputPixels: IntArray,
        outputPixels: IntArray,
        width: Int, height: Int
    )

    @JvmStatic
    external fun isNeonAvailable(): Boolean
}