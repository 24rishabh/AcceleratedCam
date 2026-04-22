package com.cod7001.accelerate.dashboard

import android.content.Context
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.util.Log
import com.cod7001.accelerate.processing.ExecutionMode
import kotlin.math.sqrt

class StressBenchmark(val durationMs: Long = 60_000L) {

    // Samples collected per-frame
    private val procNs = ArrayList<Long>(4096)
    private val e2eNs = ArrayList<Long>(4096)

    private var startNs = 0L
    private var active = false

    // Thermal & battery snapshots
    private var thermalStart = -1
    private var thermalPeak = -1
    private var thermalCurrent = -1

    private var chargeStartUah = -1L
    private var currentSumUa = 0L
    private var currentSamples = 0

    // Throttle the thermal/battery polling so we don't hammer system services
    // on every frame — once per second is plenty.
    private var lastPollNs = 0L
    private val pollIntervalNs = 1_000_000_000L

    val isActive: Boolean get() = active

    /** Elapsed ms since [start], or 0 if not started. */
    fun elapsedMs(): Long =
        if (startNs == 0L) 0L else (System.nanoTime() - startNs) / 1_000_000L

    fun start(ctx: Context) {
        procNs.clear()
        e2eNs.clear()
        currentSumUa = 0L
        currentSamples = 0
        thermalStart = readThermal(ctx)
        thermalCurrent = thermalStart
        thermalPeak = thermalStart
        chargeStartUah = readBatteryChargeUah(ctx)
        startNs = System.nanoTime()
        lastPollNs = startNs
        active = true
    }

    /**
     * Record one frame's timings. Returns true once the 60s duration
     * has elapsed — the caller should then call [buildReport].
     */
    fun recordFrame(processingNs: Long, endToEndNs: Long, ctx: Context): Boolean {
        if (!active) return false
        procNs.add(processingNs)
        e2eNs.add(endToEndNs)

        val now = System.nanoTime()
        if (now - lastPollNs >= pollIntervalNs) {
            thermalCurrent = readThermal(ctx)
            if (thermalCurrent > thermalPeak) thermalPeak = thermalCurrent
            val cur = readBatteryCurrentUa(ctx)
            if (cur != Long.MIN_VALUE) {
                currentSumUa += cur
                currentSamples++
            }
            lastPollNs = now
        }

        if (now - startNs >= durationMs * 1_000_000L) {
            active = false
            return true
        }
        return false
    }

    fun buildReport(mode: ExecutionMode, kernelName: String, ctx: Context): Report {
        val durMs = (System.nanoTime() - startNs) / 1_000_000L
        val proc = procNs.map { it / 1_000_000.0 }
        val e2e = e2eNs.map { it / 1_000_000.0 }
        val thermalEnd = readThermal(ctx)
        val chargeEndUah = readBatteryChargeUah(ctx)

        val chargeDrop = if (chargeStartUah > 0 && chargeEndUah > 0)
            chargeStartUah - chargeEndUah else 0L
        val avgCurrentUa = if (currentSamples > 0) currentSumUa / currentSamples else 0L

        return Report(
            mode = mode,
            kernelName = kernelName,
            durationMs = durMs,
            frameCount = proc.size,
            fps = if (durMs > 0) proc.size * 1000.0 / durMs else 0.0,
            procMean = proc.avgOrZero(),
            procStdev = proc.stdevOrZero(),
            procP50 = proc.percentile(50),
            procP95 = proc.percentile(95),
            procP99 = proc.percentile(99),
            procMin = proc.minOrNull() ?: 0.0,
            procMax = proc.maxOrNull() ?: 0.0,
            e2eMean = e2e.avgOrZero(),
            e2eP50 = e2e.percentile(50),
            e2eP95 = e2e.percentile(95),
            e2eP99 = e2e.percentile(99),
            thermalStart = thermalStart,
            thermalEnd = thermalEnd,
            thermalPeak = thermalPeak,
            avgBatteryCurrentUa = avgCurrentUa,
            batteryChargeDropUah = chargeDrop
        )
    }

    /** Abort an in-progress run (no report). */
    fun cancel() {
        active = false
    }

    // ═══ Report data class + logger ═══════════════════════════════

    data class Report(
        val mode: ExecutionMode,
        val kernelName: String,
        val durationMs: Long,
        val frameCount: Int,
        val fps: Double,

        val procMean: Double,
        val procStdev: Double,
        val procP50: Double,
        val procP95: Double,
        val procP99: Double,
        val procMin: Double,
        val procMax: Double,

        val e2eMean: Double,
        val e2eP50: Double,
        val e2eP95: Double,
        val e2eP99: Double,

        val thermalStart: Int,
        val thermalEnd: Int,
        val thermalPeak: Int,

        val avgBatteryCurrentUa: Long,
        val batteryChargeDropUah: Long
    )

    companion object {
        private const val TAG = "Stress"

        fun log(r: Report) {
            Log.i(TAG, "━━━━━━━━ STRESS BENCHMARK (${r.durationMs}ms) ━━━━━━━━")
            Log.i(TAG, "  mode:   ${r.mode.displayName}")
            Log.i(TAG, "  kernel: ${r.kernelName}")
            Log.i(TAG, "  frames: ${r.frameCount}   fps: %.2f".format(r.fps))
            Log.i(TAG, "")
            Log.i(TAG, "  PROCESSING LATENCY (ms)")
            Log.i(TAG, "    mean=%.2f  stdev=%.2f  min=%.2f  max=%.2f".format(
                r.procMean, r.procStdev, r.procMin, r.procMax))
            Log.i(TAG, "    p50=%.2f  p95=%.2f  p99=%.2f".format(
                r.procP50, r.procP95, r.procP99))
            Log.i(TAG, "")
            Log.i(TAG, "  END-TO-END LATENCY (ms)")
            Log.i(TAG, "    mean=%.2f  p50=%.2f  p95=%.2f  p99=%.2f".format(
                r.e2eMean, r.e2eP50, r.e2eP95, r.e2eP99))
            Log.i(TAG, "")
            Log.i(TAG, "  THERMAL STATUS  (0=NONE, 1=LIGHT, 2=MODERATE, 3=SEVERE, 4=CRITICAL)")
            Log.i(TAG, "    start=${r.thermalStart}  end=${r.thermalEnd}  peak=${r.thermalPeak}")
            if (r.thermalPeak >= 2) {
                Log.w(TAG, "    ⚠ thermal throttling detected (peak=${r.thermalPeak})")
            }
            Log.i(TAG, "")
            Log.i(TAG, "  POWER")
            if (r.avgBatteryCurrentUa != 0L) {
                // Convention on most Androids: negative = discharging.
                val mA = r.avgBatteryCurrentUa / 1000.0
                Log.i(TAG, "    avg current:   %.1f mA".format(mA))
            } else {
                Log.i(TAG, "    avg current:   (unavailable)")
            }
            if (r.batteryChargeDropUah > 0) {
                val mAh = r.batteryChargeDropUah / 1000.0
                Log.i(TAG, "    charge drop:   %.3f mAh".format(mAh))
                // ~= energy efficiency: mAh per 1000 frames
                if (r.frameCount > 0) {
                    val per1k = mAh * 1000.0 / r.frameCount
                    Log.i(TAG, "    per 1k frames: %.3f mAh".format(per1k))
                }
            } else {
                Log.i(TAG, "    charge drop:   (unavailable — device may be plugged in)")
            }
            Log.i(TAG, "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        }

        // ── System-service helpers ─────────────────────────────────

        /** Android 10+ thermal status (0=NONE … 4=CRITICAL), -1 if unavailable. */
        private fun readThermal(ctx: Context): Int {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return -1
            return try {
                val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
                pm.currentThermalStatus
            } catch (_: Exception) {
                -1
            }
        }

        /** Microamps drawn from battery. Long.MIN_VALUE if unavailable. */
        private fun readBatteryCurrentUa(ctx: Context): Long {
            return try {
                val bm = ctx.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
                bm.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
            } catch (_: Exception) {
                Long.MIN_VALUE
            }
        }

        /** Cumulative microAh charge-counter. -1 if unavailable. */
        private fun readBatteryChargeUah(ctx: Context): Long {
            return try {
                val bm = ctx.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
                bm.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)
            } catch (_: Exception) {
                -1L
            }
        }

        // ── Math ───────────────────────────────────────────────────

        private fun List<Double>.avgOrZero(): Double =
            if (isEmpty()) 0.0 else sum() / size

        private fun List<Double>.stdevOrZero(): Double {
            if (size < 2) return 0.0
            val m = avgOrZero()
            val ssq = fold(0.0) { acc, v -> acc + (v - m) * (v - m) }
            return sqrt(ssq / (size - 1))
        }

        /** Nearest-rank percentile (0..100). */
        private fun List<Double>.percentile(pct: Int): Double {
            if (isEmpty()) return 0.0
            val sorted = sorted()
            val idx = ((size - 1) * pct / 100.0).toInt().coerceIn(0, size - 1)
            return sorted[idx]
        }
    }
}
