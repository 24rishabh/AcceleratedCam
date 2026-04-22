package com.cod7001.accelerate.processing

import android.graphics.Bitmap
import android.graphics.Color
import com.cod7001.accelerate.camera.RawFrame
import kotlin.math.abs
import kotlin.math.min

class BaselineProcessor : FrameProcessor {

    override val mode = ExecutionMode.BASELINE

    // Pre-allocated working buffers (resized lazily)
    private var bufW = 0
    private var bufH = 0
    private var grayBuf: IntArray = IntArray(0)
    private var blurBuf: IntArray = IntArray(0)
    private var outBuf: IntArray = IntArray(0)

    /**
     * Process from raw YUV data — the full baseline pipeline.
     * YUV→Grayscale→Sobel, all in scalar Kotlin.
     */
    fun processRaw(frame: RawFrame): Bitmap {
        val w = frame.width
        val h = frame.height
        ensureBuffers(w, h)

        val yData = frame.yPlane
        val uData = frame.uPlane
        val vData = frame.vPlane
        val yStride = frame.yStride
        val uvStride = frame.uStride
        val uvPixelStride = frame.uvPixelStride

        // ── Step 1: YUV → Grayscale (scalar, per-pixel) ──────────
        // Combines YUV→RGB and RGB→Gray into one pass:
        //   gray = 0.299*R + 0.587*G + 0.114*B
        // With BT.601 YUV→RGB substituted in, this simplifies to
        // approximately just the Y channel (since luminance ≈ Y),
        // but we do the FULL conversion to keep it comparable to
        // what SIMD mode computes (YUV→RGB→Gray→Sobel).
        for (row in 0 until h) {
            val yRowOffset = row * yStride
            val uvRowOffset = (row shr 1) * uvStride

            for (col in 0 until w) {
                val yVal = yData[yRowOffset + col].toInt() and 0xFF
                val uvIdx = uvRowOffset + (col shr 1) * uvPixelStride
                val uVal = (uData[uvIdx].toInt() and 0xFF) - 128
                val vVal = (vData[uvIdx].toInt() and 0xFF) - 128

                // BT.601 YUV → RGB
                var r = yVal + (351 * vVal shr 8)
                var g = yVal - ((179 * vVal + 86 * uVal) shr 8)
                var b = yVal + (443 * uVal shr 8)

                if (r < 0) r = 0 else if (r > 255) r = 255
                if (g < 0) g = 0 else if (g > 255) g = 255
                if (b < 0) b = 0 else if (b > 255) b = 255

                // RGB → Grayscale (BT.601 luminance)
                grayBuf[row * w + col] = (77 * r + 150 * g + 29 * b) shr 8
            }
        }

        // ── Step 2: Kernel-dependent processing ──────────────────
        val sobelInput: IntArray
        if (KernelConfig.activeKernel == KernelConfig.Kernel.HEAVY) {
            // Heavy: bilateral 5×5 (edge-preserving). Integer math matches
            // GpuProcessor and neon_processing.c byte-for-byte so the
            // Verify button agrees across all three modes.
            bilateralBlur5x5(grayBuf, blurBuf, w, h)
            sobelInput = blurBuf
        } else {
            // Light: Sobel directly on grayscale
            sobelInput = grayBuf
        }

        // ── Step 3: Sobel 3×3 edge detection ──────────────────
        // Clear border pixels
        for (x in 0 until w) {
            outBuf[x] = Color.BLACK
            outBuf[(h - 1) * w + x] = Color.BLACK
        }
        for (y in 0 until h) {
            outBuf[y * w] = Color.BLACK
            outBuf[y * w + (w - 1)] = Color.BLACK
        }

        // Interior pixels: Sobel convolution
        for (y in 1 until h - 1) {
            val rowAbove = (y - 1) * w
            val rowCurr = y * w
            val rowBelow = (y + 1) * w

            for (x in 1 until w - 1) {
                val gx = (-sobelInput[rowAbove + x - 1] + sobelInput[rowAbove + x + 1]
                        - 2 * sobelInput[rowCurr + x - 1] + 2 * sobelInput[rowCurr + x + 1]
                        - sobelInput[rowBelow + x - 1] + sobelInput[rowBelow + x + 1])

                val gy = (-sobelInput[rowAbove + x - 1] - 2 * sobelInput[rowAbove + x] - sobelInput[rowAbove + x + 1]
                        + sobelInput[rowBelow + x - 1] + 2 * sobelInput[rowBelow + x] + sobelInput[rowBelow + x + 1])

                var mag = min(abs(gx) + abs(gy), 255)

                // Threshold only for heavy kernel
                if (KernelConfig.activeKernel == KernelConfig.Kernel.HEAVY) {
                    mag = if (mag > 50) 255 else 0
                }

                outBuf[rowCurr + x] = (0xFF shl 24) or (mag shl 16) or (mag shl 8) or mag
            }
        }

        // ── Step 3: Write output bitmap ──────────────────────────
        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        output.setPixels(outBuf, 0, w, 0, 0, w, h)
        return output
    }

    /**
     * Legacy: process from ARGB bitmap (not used in Phase 2+ pipeline,
     * kept for interface compliance).
     */
    override fun process(input: Bitmap): Bitmap {
        val w = input.width
        val h = input.height
        ensureBuffers(w, h)

        val pixelBuf = IntArray(w * h)
        input.getPixels(pixelBuf, 0, w, 0, 0, w, h)

        for (i in 0 until w * h) {
            val c = pixelBuf[i]
            grayBuf[i] = (77 * ((c shr 16) and 0xFF) + 150 * ((c shr 8) and 0xFF) + 29 * (c and 0xFF)) shr 8
        }

        for (x in 0 until w) { outBuf[x] = Color.BLACK; outBuf[(h - 1) * w + x] = Color.BLACK }
        for (y in 0 until h) { outBuf[y * w] = Color.BLACK; outBuf[y * w + (w - 1)] = Color.BLACK }

        for (y in 1 until h - 1) {
            val ra = (y - 1) * w; val rc = y * w; val rb = (y + 1) * w
            for (x in 1 until w - 1) {
                val gx = -grayBuf[ra+x-1] + grayBuf[ra+x+1] - 2*grayBuf[rc+x-1] + 2*grayBuf[rc+x+1] - grayBuf[rb+x-1] + grayBuf[rb+x+1]
                val gy = -grayBuf[ra+x-1] - 2*grayBuf[ra+x] - grayBuf[ra+x+1] + grayBuf[rb+x-1] + 2*grayBuf[rb+x] + grayBuf[rb+x+1]
                val mag = min(abs(gx) + abs(gy), 255)
                outBuf[rc + x] = (0xFF shl 24) or (mag shl 16) or (mag shl 8) or mag
            }
        }

        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        output.setPixels(outBuf, 0, w, 0, 0, w, h)
        return output
    }

    private fun ensureBuffers(w: Int, h: Int) {
        if (w != bufW || h != bufH) {
            bufW = w; bufH = h
            val size = w * h
            grayBuf = IntArray(size)
            blurBuf = IntArray(size)
            outBuf = IntArray(size)
        }
    }

    /**
     * Bilateral 5×5 scalar reference impl. Reused by GPU and SIMD via
     * their own copies — integer math deliberately lines up byte-for-byte.
     *
     * Per pixel: 25 neighbor reads + 25 range-LUT lookups + 25 MACs.
     * Border: 2-pixel frame copied through from src.
     */
    private fun bilateralBlur5x5(src: IntArray, dst: IntArray, w: Int, h: Int) {
        // Border copy (2-pixel frame).
        for (y in 0 until h) {
            if (y < 2 || y >= h - 2) {
                System.arraycopy(src, y * w, dst, y * w, w)
            } else {
                // top/bottom 2px of this row
                dst[y * w] = src[y * w]
                dst[y * w + 1] = src[y * w + 1]
                dst[y * w + w - 2] = src[y * w + w - 2]
                dst[y * w + w - 1] = src[y * w + w - 1]
            }
        }

        val spatial = SPATIAL_5x5
        val lut = RANGE_LUT

        for (y in 2 until h - 2) {
            for (x in 2 until w - 2) {
                val center = src[y * w + x]
                var sum = 0
                var wsum = 0
                var si = 0
                for (dy in -2..2) {
                    val rowBase = (y + dy) * w
                    for (dx in -2..2) {
                        val px = src[rowBase + x + dx]
                        val d = if (px >= center) px - center else center - px
                        val wr = lut[d]
                        val ws = spatial[si]
                        val wgt = ws * wr
                        sum += wgt * px
                        wsum += wgt
                        si++
                    }
                }
                dst[y * w + x] = sum / wsum
            }
        }
    }

    companion object {
        // Fixed 5×5 Gaussian spatial kernel (same shape as the old blur).
        private val SPATIAL_5x5 = intArrayOf(
            1,  4,  6,  4, 1,
            4, 16, 24, 16, 4,
            6, 24, 36, 24, 6,
            4, 16, 24, 16, 4,
            1,  4,  6,  4, 1
        )

        // Range LUT (σ=32): matches GpuProcessor.buildRangeLut() byte-for-byte.
        private val RANGE_LUT = run {
            val lut = IntArray(256)
            val denom = 2.0 * 32.0 * 32.0
            for (d in 0..255) {
                lut[d] = (255.0 * kotlin.math.exp(-(d.toDouble() * d) / denom))
                    .let { if (it < 0.0) 0.0 else if (it > 255.0) 255.0 else it }
                    .let { kotlin.math.round(it).toInt() }
            }
            lut
        }
    }
}
