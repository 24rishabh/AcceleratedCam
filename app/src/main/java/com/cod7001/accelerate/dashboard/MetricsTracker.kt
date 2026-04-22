package com.cod7001.accelerate.dashboard

import com.cod7001.accelerate.processing.ExecutionMode

<<<<<<< Updated upstream
/**
 * Collects per-frame performance metrics with EMA smoothing
 * and maintains a ring buffer of recent values for sparkline rendering.
 */
=======

>>>>>>> Stashed changes
class MetricsTracker {

    companion object {
        private const val EMA_ALPHA = 0.12
        private const val NS_TO_MS = 1_000_000.0
        const val HISTORY_SIZE = 90    // ~3 seconds at 30fps
    }

    // ── Current mode ──────────────────────────────────────────
    var currentMode: ExecutionMode = ExecutionMode.BASELINE
        private set

    // ── Smoothed values (ms) ──────────────────────────────────
    var smoothedFps: Double = 0.0;         private set
    var smoothedProcessingMs: Double = 0.0; private set
    var smoothedEndToEndMs: Double = 0.0;   private set

    // ── Peak values ───────────────────────────────────────────
    var peakProcessingMs: Double = 0.0;     private set
    var minProcessingMs: Double = Double.MAX_VALUE; private set

    // ── Frame counter ─────────────────────────────────────────
    var totalFrames: Long = 0L;             private set

    // ── History ring buffers for sparklines ────────────────────
    val fpsHistory = FloatArray(HISTORY_SIZE)
    val latencyHistory = FloatArray(HISTORY_SIZE)
    var historyIndex = 0; private set
    var historyFilled = false; private set

    // ── Internal ──────────────────────────────────────────────
    private var lastFrameTimeNs: Long = 0L
    private var initialized = false

    fun recordFrame(
        captureTimeNs: Long,
        processingNs: Long,
        displayTimeNs: Long,
        mode: ExecutionMode
    ) {
        currentMode = mode
        totalFrames++

        val processingMs = processingNs / NS_TO_MS
        val endToEndMs = (displayTimeNs - captureTimeNs) / NS_TO_MS

        // Track peak/min
        if (processingMs > peakProcessingMs) peakProcessingMs = processingMs
        if (processingMs < minProcessingMs && processingMs > 0) minProcessingMs = processingMs

        if (!initialized) {
            smoothedProcessingMs = processingMs
            smoothedEndToEndMs = endToEndMs
            smoothedFps = 0.0
            lastFrameTimeNs = displayTimeNs
            initialized = true
            return
        }

        // EMA
        smoothedProcessingMs = ema(smoothedProcessingMs, processingMs)
        smoothedEndToEndMs = ema(smoothedEndToEndMs, endToEndMs)

        val deltaNs = displayTimeNs - lastFrameTimeNs
        if (deltaNs > 0) {
            val instantFps = 1_000_000_000.0 / deltaNs
            smoothedFps = ema(smoothedFps, instantFps)
        }
        lastFrameTimeNs = displayTimeNs

        // Record to ring buffer
        fpsHistory[historyIndex] = smoothedFps.toFloat()
        latencyHistory[historyIndex] = smoothedProcessingMs.toFloat()
        historyIndex = (historyIndex + 1) % HISTORY_SIZE
        if (historyIndex == 0) historyFilled = true
    }

    fun reset() {
        smoothedFps = 0.0
        smoothedProcessingMs = 0.0
        smoothedEndToEndMs = 0.0
        peakProcessingMs = 0.0
        minProcessingMs = Double.MAX_VALUE
        totalFrames = 0
        initialized = false
        historyIndex = 0
        historyFilled = false
        fpsHistory.fill(0f)
        latencyHistory.fill(0f)
    }

    /** Number of valid samples in history */
    fun historyCount(): Int = if (historyFilled) HISTORY_SIZE else historyIndex

    private fun ema(old: Double, new: Double): Double = old + EMA_ALPHA * (new - old)
<<<<<<< Updated upstream
}
=======
}
>>>>>>> Stashed changes
