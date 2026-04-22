package com.cod7001.accelerate.processing

import android.graphics.Bitmap
import android.graphics.Matrix
import com.cod7001.accelerate.camera.RawFrame

class ProcessingPipeline {

    private val processors = mutableMapOf<ExecutionMode, FrameProcessor>()
    private var activeProcessor: FrameProcessor

    private var baselineProcessor: BaselineProcessor? = null
    private var simdProcessor: SimdProcessor? = null
    private var gpuProcessor: GpuProcessor? = null
    private var hybridProcessor: HybridProcessor? = null

    var lastProcessingNs: Long = 0L
        private set

    private val rotationMatrix = Matrix()

    init {
        val baseline = BaselineProcessor()
        processors[ExecutionMode.BASELINE] = baseline
        baselineProcessor = baseline
        activeProcessor = baseline

        val simd = SimdProcessor()
        processors[ExecutionMode.SIMD] = simd
        simdProcessor = simd

        val gpu = GpuProcessor()
        processors[ExecutionMode.GPU] = gpu
        gpuProcessor = gpu

        val hybrid = HybridProcessor(simd, gpu)
        processors[ExecutionMode.HYBRID] = hybrid
        hybridProcessor = hybrid
    }

    val currentMode: ExecutionMode
        get() = activeProcessor.mode

    fun processRawFrame(frame: RawFrame): Bitmap {
        val t0 = System.nanoTime()

        val processed: Bitmap = when (activeProcessor.mode) {
            ExecutionMode.BASELINE -> baselineProcessor!!.processRaw(frame)
            ExecutionMode.SIMD -> simdProcessor!!.processRaw(frame)
            ExecutionMode.GPU -> gpuProcessor!!.processRaw(frame)
            ExecutionMode.HYBRID -> hybridProcessor!!.processRaw(frame)
        }

        lastProcessingNs = System.nanoTime() - t0

        val result = rotateOnly(processed, frame.rotationDegrees)
        if (result !== processed) processed.recycle()
        return result
    }

    fun tryProcessRawDirect(frame: RawFrame, surfaceWidth: Int, surfaceHeight: Int): Boolean {
        if (activeProcessor.mode != ExecutionMode.GPU) return false
        val gpu = gpuProcessor ?: return false
        if (!gpu.hasAttachedSurface()) return false

        val t0 = System.nanoTime()
        val elapsed = gpu.processRawToSurface(frame, surfaceWidth, surfaceHeight)
        if (elapsed < 0L) {
            // Surface disappeared between the hasAttachedSurface() check and the
            // call (mode switch on UI thread). Fall back to bitmap path.
            return false
        }
        lastProcessingNs = System.nanoTime() - t0
        return true
    }

    /** Attach a display Surface so GPU mode can render directly to it. */
    fun attachGpuSurface(surface: android.view.Surface) {
        gpuProcessor?.attachSurface(surface)
    }

    /** Detach the display Surface. Safe to call even if none attached. */
    fun detachGpuSurface() {
        gpuProcessor?.detachSurface()
    }

    fun setMode(mode: ExecutionMode) {
        val proc = processors[mode]
            ?: throw IllegalArgumentException("Processor for $mode not registered")
        activeProcessor = proc
    }

    fun availableModes(): List<ExecutionMode> = processors.keys.toList()

    fun runVerification(frame: com.cod7001.accelerate.camera.RawFrame): CorrectnessVerifier.Result {
        val verifier = CorrectnessVerifier(
            baselineProcessor!!, simdProcessor!!, gpuProcessor!!, hybridProcessor!!
        )
        return verifier.verify(frame)
    }

    fun release() {
        processors.values.forEach { it.release() }
    }

    private fun rotateOnly(bitmap: Bitmap, degrees: Int): Bitmap {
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
