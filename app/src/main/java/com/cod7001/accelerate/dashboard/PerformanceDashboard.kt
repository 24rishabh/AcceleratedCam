package com.cod7001.accelerate.dashboard

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View
import com.cod7001.accelerate.processing.ExecutionMode
import java.util.Locale

/**
 * Redesigned performance dashboard with:
 *  - Floating card layout with rounded corners
 *  - Large hero FPS metric
 *  - Mini sparkline graphs for FPS and latency history
 *  - Color-coded status indicators with glow
 *  - Utilization pill badges
 *  - Clean typographic hierarchy
 */
class PerformanceDashboard @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    // ── Public state ──────────────────────────────────────────
    var metrics: MetricsTracker = MetricsTracker()
    var simdActive: Boolean = false
    var gpuActive: Boolean = false

    // ── Colors ────────────────────────────────────────────────
    private val colBg        = Color.argb(210, 16, 16, 28)
    private val colCard      = Color.argb(180, 24, 24, 40)
    private val colBorder    = Color.argb(40, 255, 255, 255)
    private val colCyan      = Color.rgb(0, 229, 204)
    private val colBlue      = Color.rgb(77, 140, 255)
    private val colPurple    = Color.rgb(157, 108, 255)
    private val colAmber     = Color.rgb(255, 193, 77)
    private val colGreen     = Color.rgb(0, 220, 130)
    private val colRose      = Color.rgb(255, 92, 138)
    private val colTextPri   = Color.rgb(236, 239, 244)
    private val colTextSec   = Color.rgb(136, 144, 164)
    private val colTextDim   = Color.rgb(85, 91, 110)

    // ── Paints ────────────────────────────────────────────────
    private val bgPaint = Paint().apply { color = colBg; style = Paint.Style.FILL }
    private val cardPaint = Paint().apply { color = colCard; style = Paint.Style.FILL }
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colBorder; style = Paint.Style.STROKE; strokeWidth = 1.5f
    }

    private val titlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colCyan; textSize = 24f; letterSpacing = 0.12f; typeface = Typeface.DEFAULT_BOLD
    }

    private val heroFpsPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colTextPri; textSize = 64f; typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val heroUnitPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colTextSec; textSize = 22f; typeface = Typeface.DEFAULT_BOLD
    }

    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colTextDim; textSize = 20f; letterSpacing = 0.1f
    }

    private val valuePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colTextPri; textSize = 26f; typeface = Typeface.DEFAULT_BOLD
    }

    private val smallLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colTextDim; textSize = 17f; letterSpacing = 0.08f
    }

    private val smallValuePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colTextSec; textSize = 17f; typeface = Typeface.DEFAULT_BOLD
    }

    private val modePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colAmber; textSize = 22f; typeface = Typeface.DEFAULT_BOLD; letterSpacing = 0.05f
    }

    private val sparkPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 2.5f; strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val sparkFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val pillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val pillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 16f; typeface = Typeface.DEFAULT_BOLD; letterSpacing = 0.06f
        textAlign = Paint.Align.CENTER
    }

    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        maskFilter = BlurMaskFilter(12f, BlurMaskFilter.Blur.NORMAL)
    }

    private val barBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(35, 35, 50); style = Paint.Style.FILL
    }

    private val barFgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    // ── Reusable objects ──────────────────────────────────────
    private val rect = RectF()
    private val sparkPath = Path()
    private val fillPath = Path()

    // Disable hardware acceleration for blur effects
    init {
        setLayerType(LAYER_TYPE_SOFTWARE, null)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val w = width.toFloat()
        val margin = 16f
        val cardPad = 14f
        val panelW = 280f   // dashboard panel width (left side)
        val panelLeft = margin
        val panelRight = panelLeft + panelW

        // ═══════════════════════════════════════════════════════
        //  MAIN DASHBOARD PANEL (left side, floating card)
        // ═══════════════════════════════════════════════════════
        var y = margin
        val cardTop = y
        val cardBottom = y + 500f
        rect.set(panelLeft, cardTop, panelRight, cardBottom)
        canvas.drawRoundRect(rect, 16f, 16f, bgPaint)
        canvas.drawRoundRect(rect, 16f, 16f, borderPaint)

        y += cardPad + 4f

        // ── Header ────────────────────────────────────────────
        canvas.drawText("DASHBOARD", panelLeft + cardPad, y + 18f, titlePaint)
        y += 36f

        // ── Mode pill ─────────────────────────────────────────
        val modeText = metrics.currentMode.displayName.uppercase()
        drawPill(canvas, panelLeft + cardPad, y, modeText, colAmber, Color.rgb(30, 24, 8))
        y += 38f

        // ── Hero FPS ──────────────────────────────────────────
        val fpsVal = String.format(Locale.US, "%.0f", metrics.smoothedFps)
        heroFpsPaint.color = fpsColor(metrics.smoothedFps)

        // Glow behind FPS number
        glowPaint.color = Color.argb(40, Color.red(fpsColor(metrics.smoothedFps)),
            Color.green(fpsColor(metrics.smoothedFps)),
            Color.blue(fpsColor(metrics.smoothedFps)))
        canvas.drawText(fpsVal, panelLeft + cardPad, y + 52f, glowPaint)

        canvas.drawText(fpsVal, panelLeft + cardPad, y + 52f, heroFpsPaint)
        canvas.drawText("FPS", panelLeft + cardPad + heroFpsPaint.measureText(fpsVal) + 8f,
            y + 52f, heroUnitPaint)
        y += 66f

        // ── FPS Sparkline ─────────────────────────────────────
        val sparkLeft = panelLeft + cardPad
        val sparkRight = panelRight - cardPad
        val sparkTop = y
        val sparkH = 40f
        drawSparkline(canvas, sparkLeft, sparkTop, sparkRight - sparkLeft, sparkH,
            metrics.fpsHistory, metrics.historyIndex, metrics.historyCount(),
            colCyan, 0f, 60f)
        y += sparkH + 14f

        // ── Divider ───────────────────────────────────────────
        val divPaint = Paint().apply { color = Color.argb(25, 255, 255, 255) }
        canvas.drawRect(panelLeft + cardPad, y, panelRight - cardPad, y + 1f, divPaint)
        y += 14f

        // ── Processing Latency ────────────────────────────────
        canvas.drawText("PROCESSING", panelLeft + cardPad, y + 14f, labelPaint)
        y += 8f
        val procStr = String.format(Locale.US, "%.2f ms", metrics.smoothedProcessingMs)
        valuePaint.color = latencyColor(metrics.smoothedProcessingMs)
        canvas.drawText(procStr, panelLeft + cardPad, y + 26f, valuePaint)
        valuePaint.color = colTextPri
        y += 34f

        // Latency sparkline
        drawSparkline(canvas, sparkLeft, y, sparkRight - sparkLeft, 32f,
            metrics.latencyHistory, metrics.historyIndex, metrics.historyCount(),
            colPurple, 0f, 50f)
        y += 44f

        // ── End-to-End ────────────────────────────────────────
        canvas.drawText("END-TO-END", panelLeft + cardPad, y + 14f, labelPaint)
        y += 8f
        val e2eStr = String.format(Locale.US, "%.2f ms", metrics.smoothedEndToEndMs)
        valuePaint.color = latencyColor(metrics.smoothedEndToEndMs)
        canvas.drawText(e2eStr, panelLeft + cardPad, y + 26f, valuePaint)
        valuePaint.color = colTextPri
        y += 36f

        // ── Budget bar ────────────────────────────────────────
        val barH = 8f
        rect.set(sparkLeft, y, sparkRight, y + barH)
        canvas.drawRoundRect(rect, 4f, 4f, barBgPaint)
        val fraction = (metrics.smoothedProcessingMs / 33.3).coerceIn(0.0, 1.0).toFloat()
        barFgPaint.color = budgetBarColor(fraction)
        rect.set(sparkLeft, y, sparkLeft + (sparkRight - sparkLeft) * fraction, y + barH)
        canvas.drawRoundRect(rect, 4f, 4f, barFgPaint)
        // 33ms marker
        val markerX = sparkLeft + (sparkRight - sparkLeft) * 1.0f
        canvas.drawText("33ms", markerX - smallLabelPaint.measureText("33ms"),
            y + barH + 16f, smallLabelPaint)
        y += barH + 30f

        // ═══════════════════════════════════════════════════════
        //  UTILIZATION BADGES (bottom-left)
        // ═══════════════════════════════════════════════════════
        val badgeY = cardBottom + 12f
        drawUtilBadge(canvas, panelLeft, badgeY, "SIMD", simdActive, colCyan)
        drawUtilBadge(canvas, panelLeft + 76f, badgeY, "GPU", gpuActive, colPurple)

        // ── Frame count (small, right of badges) ──────────────
        val countStr = "f: ${metrics.totalFrames}"
        canvas.drawText(countStr, panelLeft + 158f, badgeY + 20f, smallValuePaint)

        // ═══════════════════════════════════════════════════════
        //  PEAK/MIN STATS (tiny, below badges)
        // ═══════════════════════════════════════════════════════
        val statsY = badgeY + 36f
        if (metrics.totalFrames > 10) {
            val peakStr = String.format(Locale.US, "peak %.1fms", metrics.peakProcessingMs)
            val minStr = if (metrics.minProcessingMs < Double.MAX_VALUE)
                String.format(Locale.US, "min %.1fms", metrics.minProcessingMs) else ""
            canvas.drawText(peakStr, panelLeft + cardPad, statsY + 14f, smallLabelPaint)
            canvas.drawText(minStr, panelLeft + 130f, statsY + 14f, smallLabelPaint)
        }
    }

    // ═══════════════════════════════════════════════════════════
    //  Drawing Helpers
    // ═══════════════════════════════════════════════════════════

    private fun drawSparkline(
        canvas: Canvas,
        left: Float, top: Float, w: Float, h: Float,
        data: FloatArray, index: Int, count: Int,
        color: Int, minVal: Float, maxVal: Float
    ) {
        if (count < 2) return

        // Background
        rect.set(left, top, left + w, top + h)
        val sparkBg = Paint().apply {
            this.color = Color.argb(20, Color.red(color), Color.green(color), Color.blue(color))
            style = Paint.Style.FILL
        }
        canvas.drawRoundRect(rect, 6f, 6f, sparkBg)

        sparkPath.reset()
        fillPath.reset()

        val range = (maxVal - minVal).coerceAtLeast(1f)
        val step = w / (MetricsTracker.HISTORY_SIZE - 1).toFloat()

        var started = false
        val startOffset = if (count >= MetricsTracker.HISTORY_SIZE) index else 0

        for (i in 0 until count) {
            val dataIdx = (startOffset + i) % MetricsTracker.HISTORY_SIZE
            val value = data[dataIdx].coerceIn(minVal, maxVal)
            val x = left + i * step
            val y = top + h - ((value - minVal) / range) * h

            if (!started) {
                sparkPath.moveTo(x, y)
                fillPath.moveTo(x, top + h)
                fillPath.lineTo(x, y)
                started = true
            } else {
                sparkPath.lineTo(x, y)
                fillPath.lineTo(x, y)
            }
        }

        // Fill under curve
        val lastX = left + (count - 1) * step
        fillPath.lineTo(lastX, top + h)
        fillPath.close()
        sparkFillPaint.shader = LinearGradient(
            0f, top, 0f, top + h,
            Color.argb(50, Color.red(color), Color.green(color), Color.blue(color)),
            Color.argb(0, Color.red(color), Color.green(color), Color.blue(color)),
            Shader.TileMode.CLAMP
        )
        canvas.drawPath(fillPath, sparkFillPaint)

        // Stroke
        sparkPaint.color = color
        canvas.drawPath(sparkPath, sparkPaint)

        // Endpoint dot
        if (count > 0) {
            val lastIdx = (startOffset + count - 1) % MetricsTracker.HISTORY_SIZE
            val lastVal = data[lastIdx].coerceIn(minVal, maxVal)
            val dotX = left + (count - 1) * step
            val dotY = top + h - ((lastVal - minVal) / range) * h
            dotPaint.color = color
            canvas.drawCircle(dotX, dotY, 4f, dotPaint)
        }
    }

    private fun drawPill(
        canvas: Canvas, x: Float, y: Float,
        text: String, textColor: Int, bgColor: Int
    ) {
        pillTextPaint.color = textColor
        val tw = pillTextPaint.measureText(text)
        val ph = 26f
        val pw = tw + 20f
        rect.set(x, y, x + pw, y + ph)
        pillPaint.color = bgColor
        canvas.drawRoundRect(rect, 13f, 13f, pillPaint)

        // Subtle border matching text color
        val pillBorder = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(60, Color.red(textColor), Color.green(textColor), Color.blue(textColor))
            style = Paint.Style.STROKE; strokeWidth = 1f
        }
        canvas.drawRoundRect(rect, 13f, 13f, pillBorder)
        canvas.drawText(text, x + pw / 2f, y + ph - 7f, pillTextPaint)
    }

    private fun drawUtilBadge(
        canvas: Canvas, x: Float, y: Float,
        label: String, active: Boolean, activeColor: Int
    ) {
        val bw = 68f; val bh = 28f
        rect.set(x, y, x + bw, y + bh)

        if (active) {
            // Glow
            glowPaint.color = Color.argb(30, Color.red(activeColor),
                Color.green(activeColor), Color.blue(activeColor))
            canvas.drawRoundRect(rect, 8f, 8f, glowPaint)

            pillPaint.color = Color.argb(40, Color.red(activeColor),
                Color.green(activeColor), Color.blue(activeColor))
            canvas.drawRoundRect(rect, 8f, 8f, pillPaint)
            pillTextPaint.color = activeColor
        } else {
            pillPaint.color = Color.argb(60, 40, 40, 55)
            canvas.drawRoundRect(rect, 8f, 8f, pillPaint)
            pillTextPaint.color = colTextDim
        }

        // Dot
        val dotColor = if (active) activeColor else colTextDim
        dotPaint.color = dotColor
        canvas.drawCircle(x + 14f, y + bh / 2f, 4f, dotPaint)

        // Text
        pillTextPaint.textAlign = Paint.Align.LEFT
        canvas.drawText(label, x + 24f, y + bh - 8f, pillTextPaint)
        pillTextPaint.textAlign = Paint.Align.CENTER // reset
    }

    // ── Color helpers ─────────────────────────────────────────

    private fun fpsColor(fps: Double): Int = when {
        fps >= 25 -> colGreen
        fps >= 15 -> colAmber
        else -> colRose
    }

    private fun latencyColor(ms: Double): Int = when {
        ms < 15 -> colGreen
        ms < 25 -> colAmber
        else -> colRose
    }

    private fun budgetBarColor(fraction: Float): Int = when {
        fraction < 0.5f -> colGreen
        fraction < 0.8f -> colAmber
        else -> colRose
    }
}
