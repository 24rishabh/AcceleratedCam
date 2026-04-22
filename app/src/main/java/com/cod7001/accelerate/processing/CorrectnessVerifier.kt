package com.cod7001.accelerate.processing

import android.util.Log
import com.cod7001.accelerate.camera.RawFrame
import kotlin.math.abs

class CorrectnessVerifier(
    private val baseline: BaselineProcessor,
    private val simd: SimdProcessor,
    private val gpu: GpuProcessor,
    private val hybrid: HybridProcessor
) {

    data class Stats(
        val label: String,
        val maxAbsDiff: Int,
        val meanAbsDiff: Double,
        val pctOver1: Double,     // % pixels differing by more than 1
        val pctOver5: Double,     // % pixels differing by more than 5
        val pixelCount: Int
    )

    data class Result(
        val widthXHeight: String,
        val kernel: String,
        val comparisons: List<Stats>
    )

    /** Run the frame through every mode and return all pairwise comparisons. */
    fun verify(frame: RawFrame): Result {
        val bmB = baseline.processRaw(frame)
        val bmS = simd.processRaw(frame)
        val bmG = gpu.processRaw(frame)
        // Flush hybrid's 1-frame pipeline: first call primes prevGray,
        // second call actually processes `frame` through GPU Sobel+Blur.
        val bmHFlush = hybrid.processRaw(frame)
        val bmH = hybrid.processRaw(frame)
        bmHFlush.recycle()

        val w = bmB.width
        val h = bmB.height
        val n = w * h

        val pixB = IntArray(n).also { bmB.getPixels(it, 0, w, 0, 0, w, h) }
        val pixS = IntArray(n).also { bmS.getPixels(it, 0, w, 0, 0, w, h) }
        val pixG = IntArray(n).also { bmG.getPixels(it, 0, w, 0, 0, w, h) }
        val pixH = IntArray(n).also { bmH.getPixels(it, 0, w, 0, 0, w, h) }

        bmB.recycle(); bmS.recycle(); bmG.recycle(); bmH.recycle()

        val comparisons = listOf(
            compare("Baseline vs SIMD",   pixB, pixS, n),
            compare("Baseline vs GPU",    pixB, pixG, n),
            compare("Baseline vs Hybrid", pixB, pixH, n),
            compare("SIMD vs GPU",        pixS, pixG, n),
            compare("SIMD vs Hybrid",     pixS, pixH, n),
            compare("GPU vs Hybrid",      pixG, pixH, n)
        )

        return Result("${w}x${h}", KernelConfig.activeKernel.displayName, comparisons)
    }

    private fun compare(label: String, a: IntArray, b: IntArray, n: Int): Stats {
        var maxAbs = 0
        var sumAbs = 0L
        var over1 = 0
        var over5 = 0
        for (i in 0 until n) {
            // Output format is 0xAARRGGBB with R==G==B for grayscale output,
            // so the low byte gives us the gray value directly.
            val grayA = a[i] and 0xFF
            val grayB = b[i] and 0xFF
            val d = abs(grayA - grayB)
            if (d > maxAbs) maxAbs = d
            sumAbs += d
            if (d > 1) over1++
            if (d > 5) over5++
        }
        return Stats(
            label = label,
            maxAbsDiff = maxAbs,
            meanAbsDiff = sumAbs.toDouble() / n,
            pctOver1 = 100.0 * over1 / n,
            pctOver5 = 100.0 * over5 / n,
            pixelCount = n
        )
    }

    companion object {
        private const val TAG = "Verifier"

        /** Pretty-print a Result to logcat. */
        fun log(result: Result) {
            Log.i(TAG, "━━━━━━━━ CORRECTNESS VERIFICATION ━━━━━━━━")
            Log.i(TAG, "  kernel:     ${result.kernel}")
            Log.i(TAG, "  resolution: ${result.widthXHeight}")
            Log.i(TAG, "  (gray levels 0-255, on the output edge map)")
            Log.i(TAG, "")
            Log.i(TAG, "  %-22s %6s %8s %9s %9s".format(
                "comparison", "max", "mean", ">1px", ">5px"))
            result.comparisons.forEach { s ->
                Log.i(TAG, "  %-22s %6d %8.3f %8.3f%% %8.3f%%".format(
                    s.label, s.maxAbsDiff, s.meanAbsDiff, s.pctOver1, s.pctOver5))
            }
            // Flag obvious regressions
            val bad = result.comparisons.filter { it.maxAbsDiff > 10 || it.pctOver5 > 0.1 }
            if (bad.isEmpty()) {
                Log.i(TAG, "")
                Log.i(TAG, "  ✓ all modes agree within tolerance")
            } else {
                Log.w(TAG, "")
                Log.w(TAG, "  ⚠ regression suspected in:")
                bad.forEach { Log.w(TAG, "     - ${it.label}  (max=${it.maxAbsDiff}, >5px=${it.pctOver5}%)") }
            }
            Log.i(TAG, "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        }
    }
}
