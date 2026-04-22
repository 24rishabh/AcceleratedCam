package com.cod7001.accelerate.processing

import android.graphics.Bitmap
import com.cod7001.accelerate.camera.RawFrame


class SimdProcessor : FrameProcessor {

    override val mode = ExecutionMode.SIMD

    // Pre-allocated output buffer (resized lazily)
    private var outputPixels: IntArray = IntArray(0)
    private var cachedWidth = 0
    private var cachedHeight = 0

    /**
     * Process a raw YUV frame entirely in native NEON code.
     * Returns an ARGB_8888 Bitmap with the Sobel edge map.
     */
    fun processRaw(frame: RawFrame): Bitmap {
        val w = frame.width
        val h = frame.height
        ensureBuffer(w, h)

        
        val heavy = if (KernelConfig.activeKernel == KernelConfig.Kernel.HEAVY) 1 else 0
        NeonBridge.processYuvSobelNeon(
            frame.yPlane, frame.yStride,
            frame.uPlane, frame.uStride,
            frame.vPlane, frame.vStride,
            frame.uvPixelStride,
            outputPixels,
            w, h,
            heavy
        )

        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        output.setPixels(outputPixels, 0, w, 0, 0, w, h)
        return output
    }

    /**
     * Fallback: process from an ARGB bitmap (grayscale + Sobel in NEON).
     * Used when a RawFrame is not available.
     */
    override fun process(input: Bitmap): Bitmap {
        val w = input.width
        val h = input.height
        ensureBuffer(w, h)

        val inputPixels = IntArray(w * h)
        input.getPixels(inputPixels, 0, w, 0, 0, w, h)

        NeonBridge.processBitmapSobelNeon(inputPixels, outputPixels, w, h)

        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        output.setPixels(outputPixels, 0, w, 0, 0, w, h)
        return output
    }

    private fun ensureBuffer(w: Int, h: Int) {
        if (w != cachedWidth || h != cachedHeight) {
            outputPixels = IntArray(w * h)
            cachedWidth = w
            cachedHeight = h
        }
    }
}

