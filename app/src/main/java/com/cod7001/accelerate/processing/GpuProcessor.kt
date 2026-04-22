package com.cod7001.accelerate.processing

import android.graphics.Bitmap
import android.opengl.*
import android.util.Log
import com.cod7001.accelerate.camera.RawFrame
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.roundToInt

class GpuProcessor : FrameProcessor {

    override val mode = ExecutionMode.GPU

    companion object {
        private const val TAG = "GpuProcessor"
        private const val WG_X = 16
        private const val WG_Y = 16

        /** Gaussian range sigma (pixel-value units). Lower = edge-preserving. */
        private const val RANGE_SIGMA = 32.0

        fun buildRangeLut(): IntArray {
            val lut = IntArray(256)
            val denom = 2.0 * RANGE_SIGMA * RANGE_SIGMA
            for (d in 0..255) {
                lut[d] = (255.0 * exp(-(d.toDouble() * d) / denom)).roundToInt()
            }
            return lut
        }
    }

    private class UniformLoc {
        var uWidth = -1
        var uHeight = -1
        var uYStride = -1
        var uUvStride = -1
        var uUvPixelStride = -1
    }

    private var eglDisplay: android.opengl.EGLDisplay? = null
    private var eglContext: android.opengl.EGLContext? = null
    private var eglSurface: android.opengl.EGLSurface? = null     // offscreen pbuffer, always present
    private var eglConfig: android.opengl.EGLConfig? = null       // reused to create window surface
    private var displayEglSurface: android.opengl.EGLSurface? = null  // window surface on SurfaceView, nullable

    private var yuvToGrayProg = 0
    private var sobelProg = 0
    private var bilateralProg = 0       // single-pass 5×5 bilateral filter
    private var sobelThreshProg = 0
    private var unpackGrayProg = 0
    private var blitProg = 0            // ssbos[4] ARGB → outputTex (image2D RGBA8)
    private var displayProg = 0         // fullscreen-quad vertex+fragment, samples outputTex

    // Cached uniform locations (prog name, "uWidth" / "uHeight" / ...).
    private var yuvToGrayLoc = UniformLoc()
    private var sobelLoc = UniformLoc()
    private var bilateralLoc = UniformLoc()
    private var sobelThreshLoc = UniformLoc()
    private var unpackGrayLoc = UniformLoc()
    private var blitLoc = UniformLoc()
    private var displaySamplerLoc = -1
    private var displayRotLoc = -1

    // Texture the compute pipeline blits into for direct-to-surface display.
    // sized (w × h), RGBA8, allocated per-resolution alongside SSBOs.
    private var outputTex = 0

    // SSBOs:
    //   [0]=Y plane                      (upload)
    //   [1]=U plane                      (upload)
    //   [2]=V plane                      (upload)
    //   [3]=gray (uint32/pixel)          (pipeline scratch A)
    //   [4]=output ARGB                  (readback)
    //   [5]=bilateral-filtered gray      (sobel input, heavy mode only)
    //   [6]=packed gray bytes            (1 byte/pixel, hybrid upload only)
    //   [7]=range LUT (256 × uint32)     (bilateral range-weight table)
    private var ssbos = IntArray(8)
    private var cachedW = 0
    private var cachedH = 0
    private var gpuReady = false
    private var rangeLutUploaded = false

    // Reusable upload staging buffers (avoid per-frame allocation)
    private var yStaging: ByteBuffer? = null
    private var uStaging: ByteBuffer? = null
    private var vStaging: ByteBuffer? = null
    private var grayStaging: ByteBuffer? = null

    private fun ensureGpuReady() {
        if (gpuReady) return
        initEgl()
        compileShaders()
        gpuReady = true
        Log.i(TAG, "GL_RENDERER: ${GLES31.glGetString(GLES31.GL_RENDERER)}")
        Log.i(TAG, "GL_VENDOR: ${GLES31.glGetString(GLES31.GL_VENDOR)}")
        val maxWg = IntArray(3)
        GLES31.glGetIntegeri_v(GLES31.GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0, maxWg, 0)
        GLES31.glGetIntegeri_v(GLES31.GL_MAX_COMPUTE_WORK_GROUP_COUNT, 1, maxWg, 1)
        Log.i(TAG, "Max compute workgroups: ${maxWg[0]} x ${maxWg[1]}")
    }

    fun processRaw(frame: RawFrame): Bitmap {
        val w = frame.width
        val h = frame.height

        ensureGpuReady()
        EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)

        if (w != cachedW || h != cachedH) {
            allocateSsbos(w, h)
            cachedW = w
            cachedH = h
        }
        ensureRangeLutUploaded()

        runYuvComputeToSsbo4(frame, w, h)

        // ── Readback to Bitmap (used by Baseline comparison / Verify / legacy path) ──
        return readbackBitmap(w, h)
    }

    fun processRawToSurface(frame: RawFrame, surfaceWidth: Int, surfaceHeight: Int): Long {
        val displaySurf = displayEglSurface ?: return -1L

        val t0 = System.nanoTime()
        val w = frame.width
        val h = frame.height

        ensureGpuReady()
        // Bind pbuffer first so SSBO writes happen on a valid surface before swap.
        EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)

        if (w != cachedW || h != cachedH) {
            allocateSsbos(w, h)
            cachedW = w
            cachedH = h
        }
        ensureRangeLutUploaded()

        runYuvComputeToSsbo4(frame, w, h)

        // ── Blit ssbos[4] ARGB → outputTex RGBA8 image2D ──
        val gx = (w + WG_X - 1) / WG_X
        val gy = (h + WG_Y - 1) / WG_Y
        GLES31.glUseProgram(blitProg)
        GLES31.glUniform1i(blitLoc.uWidth, w)
        GLES31.glUniform1i(blitLoc.uHeight, h)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[4])
        GLES31.glBindImageTexture(0, outputTex, 0, false, 0,
            GLES31.GL_WRITE_ONLY, GLES31.GL_RGBA8)
        GLES31.glDispatchCompute(gx, gy, 1)
        GLES31.glMemoryBarrier(
            GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or GLES31.GL_TEXTURE_FETCH_BARRIER_BIT
        )

        // ── Switch to window surface, draw fullscreen quad, swap ──
        EGL14.eglMakeCurrent(eglDisplay, displaySurf, displaySurf, eglContext)
        GLES31.glViewport(0, 0, surfaceWidth, surfaceHeight)
        GLES31.glClearColor(0f, 0f, 0f, 1f)
        GLES31.glClear(GLES31.GL_COLOR_BUFFER_BIT)

        GLES31.glUseProgram(displayProg)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, outputTex)
        GLES31.glUniform1i(displaySamplerLoc, 0)
        GLES31.glUniform1i(displayRotLoc, frame.rotationDegrees)
        // 3-vertex fullscreen triangle — no VBO required, indices made
        // up inside the vertex shader from gl_VertexID.
        GLES31.glDrawArrays(GLES31.GL_TRIANGLES, 0, 3)

        EGL14.eglSwapBuffers(eglDisplay, displaySurf)

        // Restore pbuffer current so subsequent compute-only calls (Hybrid
        // sobelOnly, Verify's processRaw) work without an extra makeCurrent.
        EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)

        return System.nanoTime() - t0
    }

    private fun runYuvComputeToSsbo4(frame: RawFrame, w: Int, h: Int) {
        uploadBytesCached(ssbos[0], frame.yPlane, 0)
        uploadBytesCached(ssbos[1], frame.uPlane, 1)
        uploadBytesCached(ssbos[2], frame.vPlane, 2)

        val gx = (w + WG_X - 1) / WG_X
        val gy = (h + WG_Y - 1) / WG_Y

        // Pass 1: YUV → Grayscale (ssbos[0..2] → ssbos[3])
        GLES31.glUseProgram(yuvToGrayProg)
        GLES31.glUniform1i(yuvToGrayLoc.uWidth, w)
        GLES31.glUniform1i(yuvToGrayLoc.uHeight, h)
        GLES31.glUniform1i(yuvToGrayLoc.uYStride, frame.yStride)
        GLES31.glUniform1i(yuvToGrayLoc.uUvStride, frame.uStride)
        GLES31.glUniform1i(yuvToGrayLoc.uUvPixelStride, frame.uvPixelStride)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[0])
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssbos[1])
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 2, ssbos[2])
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 3, ssbos[3])
        GLES31.glDispatchCompute(gx, gy, 1)
        GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)

        // Pass 2: Kernel-dependent edge map → ssbos[4]
        val isHeavy = KernelConfig.activeKernel == KernelConfig.Kernel.HEAVY
        if (isHeavy) {
            dispatchBilateral(srcGray = ssbos[3], dstGray = ssbos[5], w = w, h = h, gx = gx, gy = gy)
            GLES31.glUseProgram(sobelThreshProg)
            GLES31.glUniform1i(sobelThreshLoc.uWidth, w)
            GLES31.glUniform1i(sobelThreshLoc.uHeight, h)
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[5])
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssbos[4])
            GLES31.glDispatchCompute(gx, gy, 1)
            GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
        } else {
            GLES31.glUseProgram(sobelProg)
            GLES31.glUniform1i(sobelLoc.uWidth, w)
            GLES31.glUniform1i(sobelLoc.uHeight, h)
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[3])
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssbos[4])
            GLES31.glDispatchCompute(gx, gy, 1)
            GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
        }
    }

    fun attachSurface(surface: android.view.Surface) {
        ensureGpuReady()
        detachSurface()  // tear down any previous window surface
        val attrs = intArrayOf(EGL14.EGL_NONE)
        displayEglSurface = EGL14.eglCreateWindowSurface(
            eglDisplay, eglConfig, surface, attrs, 0
        )
        if (displayEglSurface == EGL14.EGL_NO_SURFACE) {
            val err = EGL14.eglGetError()
            displayEglSurface = null
            Log.e(TAG, "eglCreateWindowSurface failed: 0x${Integer.toHexString(err)}")
        } else {
            Log.i(TAG, "Display surface attached")
        }
    }

    /** True if a display Surface is currently attached (processRawToSurface will work). */
    fun hasAttachedSurface(): Boolean =
        displayEglSurface != null && displayEglSurface != EGL14.EGL_NO_SURFACE

    /** Tear down the attached Android Surface. Safe to call if none attached. */
    fun detachSurface() {
        val s = displayEglSurface
        if (s != null && s != EGL14.EGL_NO_SURFACE) {
            // Must have a current context to destroy surfaces cleanly.
            EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)
            EGL14.eglDestroySurface(eglDisplay, s)
            Log.i(TAG, "Display surface detached")
        }
        displayEglSurface = null
    }

    private fun dispatchBilateral(
        srcGray: Int, dstGray: Int,
        w: Int, h: Int, gx: Int, gy: Int
    ) {
        GLES31.glUseProgram(bilateralProg)
        GLES31.glUniform1i(bilateralLoc.uWidth, w)
        GLES31.glUniform1i(bilateralLoc.uHeight, h)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, srcGray)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, dstGray)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 2, ssbos[7])
        GLES31.glDispatchCompute(gx, gy, 1)
        GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
    }

    override fun process(input: Bitmap): Bitmap = input

    fun sobelOnly(grayPacked: ByteArray, w: Int, h: Int): Bitmap {
        ensureGpuReady()
        EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)

        if (w != cachedW || h != cachedH) {
            allocateSsbos(w, h)
            cachedW = w
            cachedH = h
        }
        ensureRangeLutUploaded()

        // Upload packed bytes into ssbos[6] via a cached direct buffer.
        val bytes = grayPacked.size
        val existing = grayStaging
        val buf: ByteBuffer = if (existing == null || existing.capacity() < bytes) {
            val fresh = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())
            grayStaging = fresh
            fresh
        } else existing
        buf.clear()
        buf.put(grayPacked)
        buf.position(0)
        buf.limit(bytes)
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[6])
        GLES31.glBufferSubData(GLES31.GL_SHADER_STORAGE_BUFFER, 0, bytes, buf)

        val gx = (w + WG_X - 1) / WG_X
        val gy = (h + WG_Y - 1) / WG_Y

        // Unpack packed bytes → uint32/pixel (ssbos[6] → ssbos[3])
        GLES31.glUseProgram(unpackGrayProg)
        GLES31.glUniform1i(unpackGrayLoc.uWidth, w)
        GLES31.glUniform1i(unpackGrayLoc.uHeight, h)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[6])
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssbos[3])
        GLES31.glDispatchCompute(gx, gy, 1)
        GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)

        val isHeavy = KernelConfig.activeKernel == KernelConfig.Kernel.HEAVY

        if (isHeavy) {
            dispatchBilateral(srcGray = ssbos[3], dstGray = ssbos[5], w = w, h = h, gx = gx, gy = gy)

            GLES31.glUseProgram(sobelThreshProg)
            GLES31.glUniform1i(sobelThreshLoc.uWidth, w)
            GLES31.glUniform1i(sobelThreshLoc.uHeight, h)
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[5])
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssbos[4])
            GLES31.glDispatchCompute(gx, gy, 1)
            GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
        } else {
            GLES31.glUseProgram(sobelProg)
            GLES31.glUniform1i(sobelLoc.uWidth, w)
            GLES31.glUniform1i(sobelLoc.uHeight, h)
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[3])
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssbos[4])
            GLES31.glDispatchCompute(gx, gy, 1)
            GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
        }

        return readbackBitmap(w, h)
    }

    private fun readbackBitmap(w: Int, h: Int): Bitmap {
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[4])
        val mapped = GLES31.glMapBufferRange(
            GLES31.GL_SHADER_STORAGE_BUFFER, 0, w * h * 4, GLES31.GL_MAP_READ_BIT
        ) as? ByteBuffer

        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        if (mapped != null) {
            mapped.order(ByteOrder.nativeOrder())
            bmp.copyPixelsFromBuffer(mapped)
            GLES31.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
        }
        return bmp
    }

    // ── EGL Init ──────────────────────────────────────────────

    private fun initEgl() {
        eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        val ver = IntArray(2)
        EGL14.eglInitialize(eglDisplay, ver, 0, ver, 1)

        // Dual-use config: must support BOTH pbuffer (offscreen compute) and
        // window (direct-to-SurfaceView render). Any driver supports this combo.
        val cfgAttr = intArrayOf(
            EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT or EGL14.EGL_WINDOW_BIT,
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_NONE
        )
        val cfgs = arrayOfNulls<android.opengl.EGLConfig>(1)
        val nCfg = IntArray(1)
        EGL14.eglChooseConfig(eglDisplay, cfgAttr, 0, cfgs, 0, 1, nCfg, 0)
        eglConfig = cfgs[0]  // reused in attachSurface()

        val ctxAttr = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE)
        eglContext = EGL14.eglCreateContext(eglDisplay, cfgs[0], EGL14.EGL_NO_CONTEXT, ctxAttr, 0)

        val sfcAttr = intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE)
        eglSurface = EGL14.eglCreatePbufferSurface(eglDisplay, cfgs[0], sfcAttr, 0)

        EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)
        Log.i(TAG, "EGL ready: ${GLES31.glGetString(GLES31.GL_VERSION)}")
    }

    private fun compileShaders() {
        yuvToGrayProg = buildProgram(SRC_YUV_TO_GRAY)
        sobelProg = buildProgram(SRC_SOBEL)
        bilateralProg = buildProgram(SRC_BILATERAL)
        sobelThreshProg = buildProgram(SRC_SOBEL_THRESH)
        unpackGrayProg = buildProgram(SRC_UNPACK_GRAY)
        blitProg = buildProgram(SRC_BLIT_TO_IMAGE)
        displayProg = buildRenderProgram(SRC_VS_FULLSCREEN, SRC_FS_SAMPLE)

        cacheDimUniforms(yuvToGrayProg, yuvToGrayLoc, withYuv = true)
        cacheDimUniforms(sobelProg, sobelLoc)
        cacheDimUniforms(bilateralProg, bilateralLoc)
        cacheDimUniforms(sobelThreshProg, sobelThreshLoc)
        cacheDimUniforms(unpackGrayProg, unpackGrayLoc)
        cacheDimUniforms(blitProg, blitLoc)
        displaySamplerLoc = GLES31.glGetUniformLocation(displayProg, "uTex")
        displayRotLoc = GLES31.glGetUniformLocation(displayProg, "uRotDeg")

        Log.i(TAG, "Compute shaders compiled")
    }

    /** Cache uniform-location handles for a program. */
    private fun cacheDimUniforms(prog: Int, loc: UniformLoc, withYuv: Boolean = false) {
        loc.uWidth = GLES31.glGetUniformLocation(prog, "uWidth")
        loc.uHeight = GLES31.glGetUniformLocation(prog, "uHeight")
        if (withYuv) {
            loc.uYStride = GLES31.glGetUniformLocation(prog, "uYStride")
            loc.uUvStride = GLES31.glGetUniformLocation(prog, "uUvStride")
            loc.uUvPixelStride = GLES31.glGetUniformLocation(prog, "uUvPixelStride")
        }
    }

    private fun buildProgram(src: String): Int {
        val sh = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
        GLES31.glShaderSource(sh, src)
        GLES31.glCompileShader(sh)
        val ok = IntArray(1)
        GLES31.glGetShaderiv(sh, GLES31.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES31.glGetShaderInfoLog(sh)
            GLES31.glDeleteShader(sh)
            throw RuntimeException("Shader compile error: $log")
        }
        val pg = GLES31.glCreateProgram()
        GLES31.glAttachShader(pg, sh)
        GLES31.glLinkProgram(pg)
        GLES31.glGetProgramiv(pg, GLES31.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES31.glGetProgramInfoLog(pg)
            GLES31.glDeleteProgram(pg)
            throw RuntimeException("Program link error: $log")
        }
        GLES31.glDeleteShader(sh)
        return pg
    }

    /** Build a vertex+fragment program for the display blit. */
    private fun buildRenderProgram(vsSrc: String, fsSrc: String): Int {
        val vs = compileShader(GLES31.GL_VERTEX_SHADER, vsSrc)
        val fs = compileShader(GLES31.GL_FRAGMENT_SHADER, fsSrc)
        val pg = GLES31.glCreateProgram()
        GLES31.glAttachShader(pg, vs)
        GLES31.glAttachShader(pg, fs)
        GLES31.glLinkProgram(pg)
        val ok = IntArray(1)
        GLES31.glGetProgramiv(pg, GLES31.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES31.glGetProgramInfoLog(pg)
            GLES31.glDeleteProgram(pg)
            throw RuntimeException("Render program link error: $log")
        }
        GLES31.glDeleteShader(vs)
        GLES31.glDeleteShader(fs)
        return pg
    }

    private fun compileShader(type: Int, src: String): Int {
        val sh = GLES31.glCreateShader(type)
        GLES31.glShaderSource(sh, src)
        GLES31.glCompileShader(sh)
        val ok = IntArray(1)
        GLES31.glGetShaderiv(sh, GLES31.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES31.glGetShaderInfoLog(sh)
            GLES31.glDeleteShader(sh)
            throw RuntimeException("Shader compile error (type=$type): $log")
        }
        return sh
    }

    // ── SSBO Management ───────────────────────────────────────

    private fun allocateSsbos(w: Int, h: Int) {
        if (ssbos[0] != 0) GLES31.glDeleteBuffers(ssbos.size, ssbos, 0)
        GLES31.glGenBuffers(ssbos.size, ssbos, 0)
        allocBuf(ssbos[0], w * h * 2)
        allocBuf(ssbos[1], w * h)
        allocBuf(ssbos[2], w * h)
        allocBuf(ssbos[3], w * h * 4)
        allocBuf(ssbos[4], w * h * 4)
        allocBuf(ssbos[5], w * h * 4)
        allocBuf(ssbos[6], w * h)          // packed gray for hybrid upload (1 byte/pixel)
        allocBuf(ssbos[7], 256 * 4)        // range LUT (256 × uint32)
        rangeLutUploaded = false
        allocateOutputTexture(w, h)
    }

    /**
     * (Re-)create the RGBA8 texture that compute blits into for direct display.
     * Sized to match the frame. Re-allocated whenever the frame resolution changes.
     */
    private fun allocateOutputTexture(w: Int, h: Int) {
        if (outputTex != 0) {
            val del = intArrayOf(outputTex)
            GLES31.glDeleteTextures(1, del, 0)
        }
        val gen = IntArray(1)
        GLES31.glGenTextures(1, gen, 0)
        outputTex = gen[0]
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, outputTex)
        // Immutable storage — required for glBindImageTexture.
        GLES31.glTexStorage2D(GLES31.GL_TEXTURE_2D, 1, GLES31.GL_RGBA8, w, h)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_LINEAR)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_LINEAR)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_S, GLES31.GL_CLAMP_TO_EDGE)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_T, GLES31.GL_CLAMP_TO_EDGE)
    }

    private fun ensureRangeLutUploaded() {
        if (rangeLutUploaded) return
        val lut = buildRangeLut()
        val buf = ByteBuffer.allocateDirect(lut.size * 4).order(ByteOrder.nativeOrder())
        for (v in lut) buf.putInt(v)
        buf.position(0)
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[7])
        GLES31.glBufferSubData(GLES31.GL_SHADER_STORAGE_BUFFER, 0, lut.size * 4, buf)
        rangeLutUploaded = true
    }

    private fun allocBuf(id: Int, bytes: Int) {
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, id)
        GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, bytes, null, GLES31.GL_DYNAMIC_DRAW)
    }

    private fun uploadBytesCached(ssbo: Int, data: ByteArray, slot: Int) {
        val existing = when (slot) {
            0 -> yStaging
            1 -> uStaging
            else -> vStaging
        }
        val buf: ByteBuffer = if (existing == null || existing.capacity() < data.size) {
            val fresh = ByteBuffer.allocateDirect(data.size).order(ByteOrder.nativeOrder())
            when (slot) {
                0 -> yStaging = fresh
                1 -> uStaging = fresh
                else -> vStaging = fresh
            }
            fresh
        } else {
            existing
        }
        buf.clear()
        buf.put(data)
        buf.position(0)
        buf.limit(data.size)
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbo)
        GLES31.glBufferSubData(GLES31.GL_SHADER_STORAGE_BUFFER, 0, data.size, buf)
    }

    override fun release() {
        if (gpuReady) {
            // Tear down any attached window surface first — it holds a ref to
            // the Android Surface, and we want to release that before the
            // context goes away.
            detachSurface()

            EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)
            if (yuvToGrayProg != 0) GLES31.glDeleteProgram(yuvToGrayProg)
            if (sobelProg != 0) GLES31.glDeleteProgram(sobelProg)
            if (bilateralProg != 0) GLES31.glDeleteProgram(bilateralProg)
            if (sobelThreshProg != 0) GLES31.glDeleteProgram(sobelThreshProg)
            if (unpackGrayProg != 0) GLES31.glDeleteProgram(unpackGrayProg)
            if (blitProg != 0) GLES31.glDeleteProgram(blitProg)
            if (displayProg != 0) GLES31.glDeleteProgram(displayProg)
            if (outputTex != 0) {
                val del = intArrayOf(outputTex)
                GLES31.glDeleteTextures(1, del, 0)
                outputTex = 0
            }
            if (ssbos[0] != 0) GLES31.glDeleteBuffers(ssbos.size, ssbos, 0)
            EGL14.eglDestroySurface(eglDisplay, eglSurface)
            EGL14.eglDestroyContext(eglDisplay, eglContext)
            EGL14.eglTerminate(eglDisplay)
            gpuReady = false
        }
    }

    // ═══════════════════════════════════════════════════════════
    //  GLSL Compute Shaders
    // ═══════════════════════════════════════════════════════════

    private val SRC_YUV_TO_GRAY = """
#version 310 es
layout(local_size_x = ${WG_X}, local_size_y = ${WG_Y}) in;

layout(std430, binding = 0) readonly buffer YBuf  { uint yPacked[]; };
layout(std430, binding = 1) readonly buffer UBuf  { uint uPacked[]; };
layout(std430, binding = 2) readonly buffer VBuf  { uint vPacked[]; };
layout(std430, binding = 3) writeonly buffer GOut  { uint grayOut[]; };

uniform int uWidth;
uniform int uHeight;
uniform int uYStride;
uniform int uUvStride;
uniform int uUvPixelStride;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= uWidth || y >= uHeight) return;

    int yOff = y * uYStride + x;
    uint yv = (yPacked[yOff >> 2] >> ((yOff & 3) * 8)) & 0xFFu;

    int uvOff = (y / 2) * uUvStride + (x / 2) * uUvPixelStride;
    int uv = int((uPacked[uvOff >> 2] >> ((uvOff & 3) * 8)) & 0xFFu) - 128;
    int vv = int((vPacked[uvOff >> 2] >> ((uvOff & 3) * 8)) & 0xFFu) - 128;

    int r = int(yv) + (351 * vv) / 256;
    int g = int(yv) - (179 * vv + 86 * uv) / 256;
    int b = int(yv) + (443 * uv) / 256;
    r = clamp(r, 0, 255);
    g = clamp(g, 0, 255);
    b = clamp(b, 0, 255);

    uint gray = uint((77 * r + 150 * g + 29 * b) / 256);
    grayOut[y * uWidth + x] = gray;
}
""".trimIndent()

    private val SRC_SOBEL = """
#version 310 es
layout(local_size_x = ${WG_X}, local_size_y = ${WG_Y}) in;

layout(std430, binding = 0) readonly buffer GIn   { uint grayIn[]; };
layout(std430, binding = 1) writeonly buffer AOut  { uint argbOut[]; };

uniform int uWidth;
uniform int uHeight;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= uWidth || y >= uHeight) return;

    uint mag = 0u;
    if (x > 0 && x < uWidth - 1 && y > 0 && y < uHeight - 1) {
        int a = int(grayIn[(y-1)*uWidth+(x-1)]);
        int b = int(grayIn[(y-1)*uWidth+x]);
        int c = int(grayIn[(y-1)*uWidth+(x+1)]);
        int d = int(grayIn[y*uWidth+(x-1)]);
        int f = int(grayIn[y*uWidth+(x+1)]);
        int g = int(grayIn[(y+1)*uWidth+(x-1)]);
        int h = int(grayIn[(y+1)*uWidth+x]);
        int i = int(grayIn[(y+1)*uWidth+(x+1)]);

        int gx = (c + 2*f + i) - (a + 2*d + g);
        int gy = (g + 2*h + i) - (a + 2*b + c);
        mag = uint(min(abs(gx) + abs(gy), 255));
    }

    argbOut[y * uWidth + x] = 0xFF000000u | (mag << 16u) | (mag << 8u) | mag;
}
""".trimIndent()

    // ── Bilateral 5×5 filter ──────────────────────────────────
    //
    // Per pixel: 25 neighbor reads + 25 range-LUT reads + 25 int MACs
    // + one divide by accumulated weight. Not separable because the range
    // weight depends on the center pixel — each pixel has its own 5×5
    // weight matrix.
    //
    // Spatial weights match the 5×5 Gaussian [1,4,6,4,1]×[1,4,6,4,1]
    // we used to run three times; baked in as a const int[25].
    //
    // Range LUT: binding=2, 256 entries of uint, value = round(255 *
    // exp(-d² / (2σ²))) with σ=32. See GpuProcessor.buildRangeLut() —
    // SIMD and Baseline use the same formula so all three modes
    // produce byte-identical output for the Verify button.
    //
    // Border: 2-pixel frame copy-through (same contract as the old blur).

    private val SRC_BILATERAL = """
#version 310 es
layout(local_size_x = ${WG_X}, local_size_y = ${WG_Y}) in;

layout(std430, binding = 0) readonly buffer GIn   { uint grayIn[]; };
layout(std430, binding = 1) writeonly buffer GOut { uint grayOut[]; };
layout(std430, binding = 2) readonly buffer RLut  { uint rangeLut[]; };

uniform int uWidth;
uniform int uHeight;

const int SPATIAL[25] = int[25](
    1,  4,  6,  4, 1,
    4, 16, 24, 16, 4,
    6, 24, 36, 24, 6,
    4, 16, 24, 16, 4,
    1,  4,  6,  4, 1
);

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= uWidth || y >= uHeight) return;

    int idx = y * uWidth + x;

    // 2-pixel border: copy through (matches old blur semantics).
    if (x < 2 || x >= uWidth - 2 || y < 2 || y >= uHeight - 2) {
        grayOut[idx] = grayIn[idx];
        return;
    }

    int center = int(grayIn[idx]);
    int sum = 0;
    int wsum = 0;
    int si = 0;

    for (int dy = -2; dy <= 2; dy++) {
        int rowBase = (y + dy) * uWidth;
        for (int dx = -2; dx <= 2; dx++) {
            int px = int(grayIn[rowBase + x + dx]);
            int d = abs(px - center);
            int wr = int(rangeLut[d]);
            int ws = SPATIAL[si];
            int w  = ws * wr;
            sum  += w * px;
            wsum += w;
            si++;
        }
    }

    // wsum is always > 0 (center pixel contributes ws=36 × wr=255 = 9180).
    grayOut[idx] = uint(sum / wsum);
}
""".trimIndent()

    // Unpacks CPU-produced grayscale (1 byte per pixel, packed 4 per uint32)
    // into the uint32-per-pixel SSBO layout expected by SRC_SOBEL / SRC_BILATERAL.
    // Used only by the Hybrid path; saves 4× upload bandwidth vs uploading
    // one int per pixel from the CPU.
    private val SRC_UNPACK_GRAY = """
#version 310 es
layout(local_size_x = ${WG_X}, local_size_y = ${WG_Y}) in;

layout(std430, binding = 0) readonly buffer PackedIn { uint packedGray[]; };
layout(std430, binding = 1) writeonly buffer GrayOut  { uint grayOut[]; };

uniform int uWidth;
uniform int uHeight;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= uWidth || y >= uHeight) return;
    int idx = y * uWidth + x;
    uint v = (packedGray[idx >> 2] >> ((idx & 3) * 8)) & 0xFFu;
    grayOut[idx] = v;
}
""".trimIndent()

    private val SRC_SOBEL_THRESH = """
#version 310 es
layout(local_size_x = ${WG_X}, local_size_y = ${WG_Y}) in;

layout(std430, binding = 0) readonly buffer GIn   { uint grayIn[]; };
layout(std430, binding = 1) writeonly buffer AOut  { uint argbOut[]; };

uniform int uWidth;
uniform int uHeight;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= uWidth || y >= uHeight) return;

    uint mag = 0u;
    if (x > 0 && x < uWidth - 1 && y > 0 && y < uHeight - 1) {
        int a = int(grayIn[(y-1)*uWidth+(x-1)]);
        int b = int(grayIn[(y-1)*uWidth+x]);
        int c = int(grayIn[(y-1)*uWidth+(x+1)]);
        int d = int(grayIn[y*uWidth+(x-1)]);
        int f = int(grayIn[y*uWidth+(x+1)]);
        int g = int(grayIn[(y+1)*uWidth+(x-1)]);
        int h = int(grayIn[(y+1)*uWidth+x]);
        int i = int(grayIn[(y+1)*uWidth+(x+1)]);

        int gx = (c + 2*f + i) - (a + 2*d + g);
        int gy = (g + 2*h + i) - (a + 2*b + c);
        int m = min(abs(gx) + abs(gy), 255);
        mag = uint((m > 50) ? 255 : 0);
    }

    argbOut[y * uWidth + x] = 0xFF000000u | (mag << 16u) | (mag << 8u) | mag;
}
""".trimIndent()

    // ── Blit: SSBO (ARGB uint32) → RGBA8 image2D ──────────────
    //
    // The final compute pass writes the edge map into ssbos[4] as packed
    // ARGB uint32 (one pixel per element) — that format is what Bitmap
    // readback expects. For direct-to-surface display we need the same
    // pixel data inside an RGBA8 texture so the fragment shader can
    // sample it. This compute pass does that translation in one dispatch,
    // no CPU round-trip.
    //
    // Since the edge map is grayscale (R==G==B==mag, A==0xFF), we just
    // read the low byte and store (m,m,m,1) — one uint load + one
    // imageStore per texel. Cheap.
    private val SRC_BLIT_TO_IMAGE = """
#version 310 es
layout(local_size_x = ${WG_X}, local_size_y = ${WG_Y}) in;

layout(std430, binding = 0) readonly buffer ArgbIn { uint argbIn[]; };
layout(rgba8, binding = 0) writeonly uniform highp image2D outImg;

uniform int uWidth;
uniform int uHeight;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= uWidth || y >= uHeight) return;
    uint v = argbIn[y * uWidth + x];
    float m = float(v & 0xFFu) / 255.0;   // R==G==B==mag, pick any
    imageStore(outImg, ivec2(x, y), vec4(m, m, m, 1.0));
}
""".trimIndent()

    // ── Fullscreen quad vertex shader ────────────────────────
    //
    // Attribute-less "fullscreen triangle" trick — three vertices cover the
    // whole viewport with a single triangle. Saves a VBO allocation and one
    // draw command setup. gl_VertexID gives us 0, 1, 2 on each invocation.
    //
    //   ID=0 → (0,0) → NDC (-1,-1), tex (0,0)  bottom-left
    //   ID=1 → (2,0) → NDC ( 3,-1), tex (2,0)  far-right (clipped)
    //   ID=2 → (0,2) → NDC (-1, 3), tex (0,2)  far-up   (clipped)
    //
    // After clipping, the visible portion of the triangle covers exactly
    // the [-1..1]×[-1..1] viewport with tex coords [0..1]×[0..1].
    private val SRC_VS_FULLSCREEN = """
#version 310 es
out vec2 vTex;
void main() {
    vec2 pos = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
    vTex = pos;
}
""".trimIndent()

    // ── Fullscreen quad fragment shader ──────────────────────
    //
    // Samples the output texture with rotation applied so the image
    // appears upright on screen — equivalent to the CPU path's
    // `Bitmap.createBitmap(..., rotationMatrix, ...)` in ProcessingPipeline.
    //
    // The math (see derivation in git history):
    //   imageStore writes texel (x,y) with y=0 = camera's top row, so sampling
    //   at tv=0 gets camera's top row. vTex.y=1 is top of screen. So with no
    //   rotation we sample (vTex.x, 1 - vTex.y) — which flips Y to put
    //   "camera top" at "screen top."
    //
    //   For 90° CW rotation: dest(dx,dy) ← source(dy, Th-1-dx), which in UV
    //   (dest dv=0 at top of display, screen vTex.y=1 at top) becomes
    //   (1 - vTex.y, 1 - vTex.x). Similar derivations for 180° and 270°.
    private val SRC_FS_SAMPLE = """
#version 310 es
precision mediump float;
in vec2 vTex;
out vec4 fragColor;
uniform sampler2D uTex;
uniform int uRotDeg;
void main() {
    vec2 uv;
    if (uRotDeg == 90)       uv = vec2(1.0 - vTex.y, 1.0 - vTex.x);
    else if (uRotDeg == 180) uv = vec2(1.0 - vTex.x, vTex.y);
    else if (uRotDeg == 270) uv = vec2(vTex.y, vTex.x);
    else                     uv = vec2(vTex.x, 1.0 - vTex.y);
    fragColor = texture(uTex, uv);
}
""".trimIndent()
}
