package com.cod7001.accelerate

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.util.Size
import android.view.SurfaceHolder
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.cod7001.accelerate.camera.FrameAnalyzer
import com.cod7001.accelerate.camera.RawFrame
import com.cod7001.accelerate.dashboard.MetricsTracker
import com.cod7001.accelerate.dashboard.StressBenchmark
import com.cod7001.accelerate.databinding.ActivityMainBinding
import com.cod7001.accelerate.processing.CorrectnessVerifier
import com.cod7001.accelerate.processing.ExecutionMode
import com.cod7001.accelerate.processing.KernelConfig
import com.cod7001.accelerate.processing.NeonBridge
import com.cod7001.accelerate.processing.ProcessingPipeline
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Main activity: fullscreen processed output with PiP camera preview
 * and floating performance dashboard overlay.
 *
 * Phase 2: SIMD button enabled, runtime mode switching between
 * Baseline (Kotlin) and SIMD (ARM NEON) paths.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var pipeline: ProcessingPipeline
    private lateinit var metricsTracker: MetricsTracker
    private lateinit var analysisExecutor: ExecutorService

    // Dashboard refresh throttle (~20 Hz)
    private var lastDashboardRefreshNs = 0L
    private val dashboardRefreshIntervalNs = 50_000_000L

    // ── Diagnostics ──────────────────────────────────────────────
    // "Verify on next frame" — set by Verify button, consumed on analysis thread
    private val pendingVerify = AtomicBoolean(false)
    // Active stress run — volatile so analysis thread sees UI-thread writes promptly
    @Volatile private var stressBench: StressBenchmark? = null

    // ── GPU direct-to-surface state ───────────────────────────────
    // Cached surface dimensions (set by SurfaceHolder.Callback on UI thread,
    // read by analysis thread). Volatile because there's no synchronization
    // between the callback and the per-frame read. A stale value is fine —
    // we just pass slightly wrong viewport dimensions for one frame.
    @Volatile private var gpuSurfaceWidth = 0
    @Volatile private var gpuSurfaceHeight = 0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        pipeline = ProcessingPipeline()
        metricsTracker = MetricsTracker()
        analysisExecutor = Executors.newSingleThreadExecutor()

        binding.dashboard.metrics = metricsTracker
        setupModeButtons()
        setupGpuSurface()

        // Log NEON availability
        val neonAvailable = try { NeonBridge.isNeonAvailable() } catch (e: Exception) { false }
        Log.i(TAG, "ARM NEON available: $neonAvailable")

        if (hasCameraPermission()) {
            startCamera()
        } else {
            requestCameraPermission()
        }
    }

    /**
     * Wire up the GPU direct-render SurfaceView. The Surface is attached
     * to GpuProcessor via the analysis thread (same thread that issues
     * GL calls), so EGL context state stays consistent.
     */
    private fun setupGpuSurface() {
        binding.gpuSurface.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                val surface = holder.surface
                analysisExecutor.execute { pipeline.attachGpuSurface(surface) }
            }

            override fun surfaceChanged(
                holder: SurfaceHolder, format: Int, width: Int, height: Int
            ) {
                gpuSurfaceWidth = width
                gpuSurfaceHeight = height
            }

            override fun surfaceDestroyed(holder: SurfaceHolder) {
                gpuSurfaceWidth = 0
                gpuSurfaceHeight = 0
                analysisExecutor.execute { pipeline.detachGpuSurface() }
            }
        })
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExecutor.shutdown()
        pipeline.release()
    }

    // ── Camera ────────────────────────────────────────────────

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder()
                .build()
                .also { it.setSurfaceProvider(binding.previewView.surfaceProvider) }

            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(960, 540))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_BLOCK_PRODUCER)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .build()

            analysis.setAnalyzer(analysisExecutor, FrameAnalyzer { frame ->
                processAndDisplay(frame)
            })

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    analysis
                )
                Log.i(TAG, "Camera bound successfully")
            } catch (e: Exception) {
                Log.e(TAG, "Camera bind failed", e)
                Toast.makeText(this, "Camera initialization failed", Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    // ── Frame Processing ──────────────────────────────────────

    private fun processAndDisplay(frame: RawFrame) {
        // ── Correctness verification (if requested) ─────────────────
        // Runs BEFORE the normal pipeline so the verification's own
        // timing doesn't pollute the metricsTracker.
        if (pendingVerify.compareAndSet(true, false)) {
            try {
                val result = pipeline.runVerification(frame)
                CorrectnessVerifier.log(result)
                runOnUiThread {
                    Toast.makeText(this, "Verification complete — see Logcat (tag: Verifier)",
                        Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                Log.e(TAG, "Verification failed", e)
                runOnUiThread {
                    Toast.makeText(this, "Verification failed: ${e.message}",
                        Toast.LENGTH_LONG).show()
                }
            }
            // Fall through to normal processing.
            // Reset mode back to the active one (Hybrid state is mildly dirty
            // after verify, but the next 1-2 frames will self-correct).
        }

        // ── Direct-to-surface fast path (GPU mode only, when SurfaceView ready) ──
        // Skips Bitmap allocation, SSBO→CPU readback, and setImageBitmap.
        // Falls back to the Bitmap path if the surface isn't attached yet.
        val sw = gpuSurfaceWidth
        val sh = gpuSurfaceHeight
        val directRendered = sw > 0 && sh > 0 &&
            pipeline.tryProcessRawDirect(frame, sw, sh)

        if (!directRendered) {
            val processed = pipeline.processRawFrame(frame)
            runOnUiThread {
                binding.processedView.setImageBitmap(processed)
            }
        }

        // Stamp AFTER both paths complete. The direct path does its work inside
        // tryProcessRawDirect; the fallback path does it inside processRawFrame.
        // If we stamped between the two, e2e would clock at ~the cost of
        // tryProcessRawDirect returning false (microseconds), which made SIMD
        // and Baseline look impossibly fast end-to-end.
        val displayNs = System.nanoTime()

        metricsTracker.recordFrame(
            captureTimeNs = frame.captureTimeNs,
            processingNs = pipeline.lastProcessingNs,
            displayTimeNs = displayNs,
            mode = pipeline.currentMode
        )

        // ── Stress benchmark sampling ──────────────────────────────
        stressBench?.let { bench ->
            val e2eNs = displayNs - frame.captureTimeNs
            val finished = bench.recordFrame(pipeline.lastProcessingNs, e2eNs, this)
            if (finished) {
                val report = bench.buildReport(
                    pipeline.currentMode,
                    KernelConfig.activeKernel.displayName,
                    this
                )
                StressBenchmark.log(report)
                stressBench = null
                runOnUiThread {
                    onStressFinished(report)
                }
            }
        }

        runOnUiThread {
            val now = System.nanoTime()
            if (now - lastDashboardRefreshNs > dashboardRefreshIntervalNs) {
                binding.dashboard.simdActive = pipeline.currentMode == ExecutionMode.SIMD
                        || pipeline.currentMode == ExecutionMode.HYBRID
                binding.dashboard.gpuActive = pipeline.currentMode == ExecutionMode.GPU
                        || pipeline.currentMode == ExecutionMode.HYBRID
                binding.dashboard.invalidate()
                lastDashboardRefreshNs = now
            }
        }
    }

    // ── Mode Switching ────────────────────────────────────────

    private fun setupModeButtons() {
        // Kernel toggle
        binding.btnKernelLight.setOnClickListener { switchKernel(KernelConfig.Kernel.LIGHT) }
        binding.btnKernelHeavy.setOnClickListener { switchKernel(KernelConfig.Kernel.HEAVY) }

        // Mode buttons
        binding.btnBaseline.setOnClickListener { switchMode(ExecutionMode.BASELINE) }
        binding.btnSimd.setOnClickListener { switchMode(ExecutionMode.SIMD) }
        binding.btnGpu.setOnClickListener { switchMode(ExecutionMode.GPU) }
        binding.btnHybrid.setOnClickListener { switchMode(ExecutionMode.HYBRID) }

        // Enable all buttons (Phase 3)
        binding.btnSimd.isEnabled = true
        binding.btnSimd.alpha = 1.0f
        binding.btnGpu.isEnabled = true
        binding.btnGpu.alpha = 1.0f
        binding.btnHybrid.isEnabled = true
        binding.btnHybrid.alpha = 1.0f

        // ── Diagnostics buttons ──────────────────────────────────
        binding.btnVerify.setOnClickListener { onVerifyClicked() }
        binding.btnStress.setOnClickListener { onStressClicked() }

        // Set initial active state
        switchKernel(KernelConfig.Kernel.LIGHT)
        switchMode(ExecutionMode.BASELINE)
    }

    // ── Diagnostics ──────────────────────────────────────────

    private fun onVerifyClicked() {
        if (pendingVerify.compareAndSet(false, true)) {
            Toast.makeText(this, "Verifying on next frame…", Toast.LENGTH_SHORT).show()
        }
    }

    private fun onStressClicked() {
        val existing = stressBench
        if (existing != null && existing.isActive) {
            // Second press = cancel
            existing.cancel()
            stressBench = null
            setDiagButtonsForStress(running = false)
            Toast.makeText(this, "Stress benchmark cancelled", Toast.LENGTH_SHORT).show()
            return
        }

        val bench = StressBenchmark(durationMs = 60_000L)
        bench.start(this)
        stressBench = bench
        setDiagButtonsForStress(running = true)
        Toast.makeText(
            this,
            "Stress benchmark running: ${pipeline.currentMode.displayName}, " +
                    "${KernelConfig.activeKernel.displayName}, 60s…",
            Toast.LENGTH_LONG
        ).show()
        Log.i(TAG, "Stress started: mode=${pipeline.currentMode.displayName} " +
                "kernel=${KernelConfig.activeKernel.displayName}")
    }

    /** Runs on UI thread via runOnUiThread — safe to touch views / show toasts. */
    private fun onStressFinished(report: StressBenchmark.Report) {
        setDiagButtonsForStress(running = false)
        val summary = "Stress done: %d frames, %.1f fps | p95=%.1fms p99=%.1fms | peak thermal=%d"
            .format(
                report.frameCount, report.fps,
                report.procP95, report.procP99, report.thermalPeak
            )
        Toast.makeText(this, summary, Toast.LENGTH_LONG).show()
    }

    /** Disable mode/kernel switches during a stress run so data stays clean. */
    private fun setDiagButtonsForStress(running: Boolean) {
        val alpha = if (running) 0.4f else 1.0f
        val enabled = !running
        listOf(
            binding.btnBaseline, binding.btnSimd, binding.btnGpu, binding.btnHybrid,
            binding.btnKernelLight, binding.btnKernelHeavy, binding.btnVerify
        ).forEach {
            it.isEnabled = enabled
            it.alpha = alpha
        }
        binding.btnStress.text = if (running) "Cancel" else "Stress 60s"
    }

    private fun switchKernel(kernel: KernelConfig.Kernel) {
        KernelConfig.activeKernel = kernel
        metricsTracker.reset()
        Toast.makeText(this, "Kernel: ${kernel.displayName}", Toast.LENGTH_SHORT).show()

        val active = android.content.res.ColorStateList.valueOf(android.graphics.Color.parseColor("#028090"))
        val inactive = android.content.res.ColorStateList.valueOf(android.graphics.Color.TRANSPARENT)
        val border = android.content.res.ColorStateList.valueOf(android.graphics.Color.parseColor("#555555"))

        binding.btnKernelLight.backgroundTintList = if (kernel == KernelConfig.Kernel.LIGHT) active else inactive
        binding.btnKernelLight.setTextColor(if (kernel == KernelConfig.Kernel.LIGHT) android.graphics.Color.WHITE else android.graphics.Color.LTGRAY)
        binding.btnKernelLight.strokeColor = if (kernel == KernelConfig.Kernel.LIGHT) active else border

        binding.btnKernelHeavy.backgroundTintList = if (kernel == KernelConfig.Kernel.HEAVY) active else inactive
        binding.btnKernelHeavy.setTextColor(if (kernel == KernelConfig.Kernel.HEAVY) android.graphics.Color.WHITE else android.graphics.Color.LTGRAY)
        binding.btnKernelHeavy.strokeColor = if (kernel == KernelConfig.Kernel.HEAVY) active else border
    }

    private fun switchMode(mode: ExecutionMode) {
        try {
            pipeline.setMode(mode)
            metricsTracker.reset()
            Toast.makeText(this, "Switched to ${mode.displayName}", Toast.LENGTH_SHORT).show()

            // Route display: GPU mode uses the direct-render SurfaceView,
            // everything else goes through the ImageView. The SurfaceView is
            // GONE when unused so its backing Surface is destroyed (driving
            // the detach callback); ImageView becomes INVISIBLE when GPU is
            // active so the Surface (rendered behind the window) shows through.
            if (mode == ExecutionMode.GPU) {
                binding.gpuSurface.visibility = View.VISIBLE
                binding.processedView.visibility = View.INVISIBLE
            } else {
                binding.gpuSurface.visibility = View.GONE
                binding.processedView.visibility = View.VISIBLE
            }

            val active = android.content.res.ColorStateList.valueOf(android.graphics.Color.parseColor("#00E5CC"))
            val inactive = android.content.res.ColorStateList.valueOf(android.graphics.Color.TRANSPARENT)
            val border = android.content.res.ColorStateList.valueOf(android.graphics.Color.parseColor("#555555"))

            listOf(
                binding.btnBaseline to ExecutionMode.BASELINE,
                binding.btnSimd to ExecutionMode.SIMD,
                binding.btnGpu to ExecutionMode.GPU,
                binding.btnHybrid to ExecutionMode.HYBRID
            ).forEach { (btn, m) ->
                btn.backgroundTintList = if (mode == m) active else inactive
                btn.setTextColor(if (mode == m) android.graphics.Color.BLACK else android.graphics.Color.LTGRAY)
                btn.strokeColor = if (mode == m) active else border
            }
        } catch (e: IllegalArgumentException) {
            Toast.makeText(this, "Not available yet: ${mode.displayName}", Toast.LENGTH_SHORT).show()
        }
    }

    // ── Permissions ───────────────────────────────────────────

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera()
        else {
            Toast.makeText(this, "Camera permission is required", Toast.LENGTH_LONG).show()
            finish()
        }
    }

    private fun requestCameraPermission() {
        permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    companion object {
        private const val TAG = "AccelerateApp"
    }
}
