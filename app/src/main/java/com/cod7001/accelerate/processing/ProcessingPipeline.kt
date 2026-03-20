package com.cod7001.accelerate.processing

import android.graphics.Bitmap
import android.graphics.Matrix
import com.cod7001.accelerate.camera.RawFrame

class ProcessingPipeline {

    private val processors = mutableMapOf<ExecutionMode, FrameProcessor>()
    private var activeProcessor: FrameProcessor

    // Typed references for raw-frame fast paths
    private var baselineProcessor: BaselineProcessor? = null
    private var simdProcessor: SimdProcessor? = null

    // Latest timing (nanoseconds)
    var lastProcessingNs: Long = 0L
        private set

    // Rotate + scale
    private val rotationMatrix = Matrix()

    init {
        val baseline = BaselineProcessor()
        processors[ExecutionMode.BASELINE] = baseline
        baselineProcessor = baseline
        activeProcessor = baseline

        val simd = SimdProcessor()
        processors[ExecutionMode.SIMD] = simd
        simdProcessor = simd
    }

    val currentMode: ExecutionMode
        get() = activeProcessor.mode

    /**
     * Process a raw YUV frame. Both baseline and SIMD handle the
     * full YUV→Sobel pipeline internally — the timing includes
     * everything from raw YUV bytes to the final edge-map bitmap.
     *
     * Only rotation and scaling happen outside the timed section
     * (these are identical overhead for both modes).
     */
    fun processRawFrame(frame: RawFrame): Bitmap {
        val t0 = System.nanoTime()
        val processed: Bitmap

        when (activeProcessor.mode) {
            ExecutionMode.SIMD -> {
                processed = simdProcessor!!.processRaw(frame)
            }
            ExecutionMode.BASELINE -> {
                processed = baselineProcessor!!.processRaw(frame)
            }
            else -> {
                // Future modes: fallback to baseline
                processed = baselineProcessor!!.processRaw(frame)
            }
        }

        lastProcessingNs = System.nanoTime() - t0

        // Rotation + scaling (identical cost for both modes, not timed)
        val result = rotateAndScale(processed, frame.rotationDegrees)
        if (result !== processed) processed.recycle()
        return result
    }

    fun setMode(mode: ExecutionMode) {
        val proc = processors[mode]
            ?: throw IllegalArgumentException("Processor for $mode not registered (coming in future phase)")
        activeProcessor = proc
    }

    fun availableModes(): List<ExecutionMode> = processors.keys.toList()

    fun release() {
        processors.values.forEach { it.release() }
    }

    private fun rotateAndScale(bitmap: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return bitmap
        rotationMatrix.reset()
        rotationMatrix.postRotate(degrees.toFloat())
        val rotated = Bitmap.createBitmap(
            bitmap, 0, 0, bitmap.width, bitmap.height, rotationMatrix, false
        )
        if (rotated !== bitmap) bitmap.recycle()
        return rotated
    }
}
