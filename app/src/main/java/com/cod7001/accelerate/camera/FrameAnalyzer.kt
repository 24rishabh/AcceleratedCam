package com.cod7001.accelerate.camera

import android.graphics.ImageFormat
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy

class FrameAnalyzer(
    private val onFrame: (RawFrame) -> Unit
) : ImageAnalysis.Analyzer {

    override fun analyze(image: ImageProxy) {
        val captureTime = System.nanoTime()

        try {
            if (image.format != ImageFormat.YUV_420_888) return

            val yPlane = image.planes[0]
            val uPlane = image.planes[1]
            val vPlane = image.planes[2]

            /* Copy plane data out of the camera buffer */
            val yBuf = yPlane.buffer.duplicate()
            val uBuf = uPlane.buffer.duplicate()
            val vBuf = vPlane.buffer.duplicate()

            val yBytes = ByteArray(yBuf.remaining()).also { yBuf.get(it) }
            val uBytes = ByteArray(uBuf.remaining()).also { uBuf.get(it) }
            val vBytes = ByteArray(vBuf.remaining()).also { vBuf.get(it) }

            val frame = RawFrame(
                yPlane = yBytes,
                yStride = yPlane.rowStride,
                uPlane = uBytes,
                uStride = uPlane.rowStride,
                vPlane = vBytes,
                vStride = vPlane.rowStride,
                uvPixelStride = uPlane.pixelStride,
                width = image.width,
                height = image.height,
                rotationDegrees = image.imageInfo.rotationDegrees,
                captureTimeNs = captureTime
            )

            onFrame(frame)
        } finally {
            image.close()
        }
    }
}