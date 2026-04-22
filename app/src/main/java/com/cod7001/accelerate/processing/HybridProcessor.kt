package com.cod7001.accelerate.processing

import android.graphics.Bitmap
import com.cod7001.accelerate.camera.RawFrame
import java.util.concurrent.Executors

/**
 * Hybrid processor: TRUE parallel SIMD + GPU via pipeline parallelism across frames.
 *
 * On every frame, both pieces of hardware work SIMULTANEOUSLY:
 *   - Worker thread (CPU/NEON): YUV → Gray (packed bytes) for frame N → ring[N%2]
 *   - Main thread   (GPU):       Unpack + Blur 3× + Sobel + Threshold on frame N−1
 *   - Join worker before returning
 *
 * Per-frame wall-clock ≈ max(SIMD_YUVGray, GPU_blurSobel), not sum.
 * Trade: 1 frame of display latency (returned bitmap is from frame N−1).
 *
 * Gray buffers are ByteArrays (1 byte/pixel) — 4× less data to hand to the
 * GPU than the previous IntArray-per-pixel layout. The GPU unpacks the
 * packed bytes into its uint32-per-pixel working format in a single
 * lightweight compute dispatch before Sobel.
 *
 * Falls back to serial path for the very first frame (no previous gray yet).
 */
class HybridProcessor(
    private val simd: SimdProcessor,
    private val gpu: GpuProcessor
) : FrameProcessor {

    override val mode = ExecutionMode.HYBRID

    // Ring of 2 gray buffers (1 byte/pixel) — SIMD writes one slot, GPU reads the other.
    private val grayRing = arrayOf(ByteArray(0), ByteArray(0))
    private var cachedW = 0
    private var cachedH = 0
    private var frameIdx = 0
    private var hasPrevious = false

    // Single-thread worker for SIMD — avoids thread-create overhead per frame
    private val simdExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "hybrid-simd").apply { priority = Thread.MAX_PRIORITY }
    }

    fun processRaw(frame: RawFrame): Bitmap {
        val w = frame.width
        val h = frame.height

        if (w != cachedW || h != cachedH) {
            grayRing[0] = ByteArray(w * h)
            grayRing[1] = ByteArray(w * h)
            cachedW = w
            cachedH = h
            hasPrevious = false
            frameIdx = 0
        }

        val curSlot = frameIdx % 2
        val prevSlot = 1 - curSlot
        val curGray = grayRing[curSlot]
        val prevGray = grayRing[prevSlot]

        // Capture plane refs (frame object not thread-safe across task boundaries)
        val yP = frame.yPlane; val yS = frame.yStride
        val uP = frame.uPlane; val uS = frame.uStride
        val vP = frame.vPlane; val vS = frame.vStride
        val uvPx = frame.uvPixelStride

        // ── Dispatch SIMD for CURRENT frame on worker thread ──
        val simdFuture = simdExecutor.submit {
            NeonBridge.processYuvToGrayBytesNeon(
                yP, yS, uP, uS, vP, vS, uvPx,
                curGray, w, h
            )
        }

        // ── Concurrently: GPU processes PREVIOUS gray on main thread ──
        val result: Bitmap = if (hasPrevious) {
            gpu.sobelOnly(prevGray, w, h)
        } else {
            // First frame: no previous — wait for SIMD then GPU the current
            simdFuture.get()
            gpu.sobelOnly(curGray, w, h)
        }

        // Ensure SIMD is finished before the next frame reuses this slot
        if (hasPrevious) simdFuture.get()

        hasPrevious = true
        frameIdx++

        return result
    }

    override fun process(input: Bitmap): Bitmap = input

    override fun release() {
        simdExecutor.shutdown()
    }
}
