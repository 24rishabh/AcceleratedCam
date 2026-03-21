package com.cod7001.accelerate

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.util.Size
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
import com.cod7001.accelerate.databinding.ActivityMainBinding
import com.cod7001.accelerate.processing.ExecutionMode
import com.cod7001.accelerate.processing.NeonBridge
import com.cod7001.accelerate.processing.ProcessingPipeline
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy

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

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        pipeline = ProcessingPipeline()
        metricsTracker = MetricsTracker()
        analysisExecutor = Executors.newSingleThreadExecutor()

        binding.dashboard.metrics = metricsTracker
        setupModeButtons()

        // Log NEON availability
        val neonAvailable = try { NeonBridge.isNeonAvailable() } catch (e: Exception) { false }
        Log.i(TAG, "ARM NEON available: $neonAvailable")

        if (hasCameraPermission()) {
            startCamera()
        } else {
            requestCameraPermission()
        }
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
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                Size(1920, 1080),
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                            )
                        )
                        .build()
                )
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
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
        val processed = pipeline.processRawFrame(frame)
        val displayNs = System.nanoTime()

        metricsTracker.recordFrame(
            captureTimeNs = frame.captureTimeNs,
            processingNs = pipeline.lastProcessingNs,
            displayTimeNs = displayNs,
            mode = pipeline.currentMode
        )

        runOnUiThread {
            binding.processedView.setImageBitmap(processed)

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
        binding.btnBaseline.setOnClickListener { switchMode(ExecutionMode.BASELINE) }
        binding.btnSimd.setOnClickListener { switchMode(ExecutionMode.SIMD) }
        binding.btnGpu.setOnClickListener { switchMode(ExecutionMode.GPU) }
        binding.btnHybrid.setOnClickListener { switchMode(ExecutionMode.HYBRID) }

        // Enable SIMD button (Phase 2)
        binding.btnSimd.isEnabled = true
        binding.btnSimd.alpha = 1.0f
    }

    private fun switchMode(mode: ExecutionMode) {
        try {
            pipeline.setMode(mode)
            metricsTracker.reset()
            Toast.makeText(this, "Switched to ${mode.displayName}", Toast.LENGTH_SHORT).show()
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
