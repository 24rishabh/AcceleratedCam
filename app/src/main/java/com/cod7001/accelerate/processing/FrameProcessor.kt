package com.cod7001.accelerate.processing

import android.graphics.Bitmap


interface FrameProcessor {
    val mode: ExecutionMode

    /**
     * Process a single frame.
     * @param input ARGB_8888 bitmap from camera
     * @return processed ARGB_8888 bitmap (same dimensions)
     */
    fun process(input: Bitmap): Bitmap

    /**
     * Release any resources held by this processor.
     */
    fun release() {}
}
