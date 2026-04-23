
#include <jni.h>
#include <android/log.h>
#include <android/bitmap.h>
#include <stdlib.h>
#include <string.h>

#define TAG "NeonBridge"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

/* External declarations from neon_processing.c */
extern void yuv420_to_argb_neon(
    const uint8_t* y_plane, int y_stride,
    const uint8_t* u_plane, int u_stride,
    const uint8_t* v_plane, int v_stride,
    int uv_pixel_stride,
    uint32_t* argb_out,
    int width, int height);

extern void argb_to_gray_neon(
    const uint32_t* argb_in, uint8_t* gray_out, int num_pixels);

extern void sobel_edge_neon(
    const uint8_t* gray_in, uint32_t* argb_out, int width, int height);

extern void gaussian_blur_5x5(
    const uint8_t* gray_in, uint8_t* gray_out, int width, int height);

extern void threshold_neon(
    uint32_t* argb_buf, int num_pixels, uint8_t thresh);

extern void process_yuv_sobel_neon(
    const uint8_t* y_plane, int y_stride,
    const uint8_t* u_plane, int u_stride,
    const uint8_t* v_plane, int v_stride,
    int uv_pixel_stride,
    uint32_t* argb_out,
    uint32_t* argb_temp,
    uint8_t* gray_temp,
    int width, int height,
    int use_heavy);


/* ── Persistent scratch buffers (avoid malloc/free per frame) ── */
static uint32_t* s_argb_temp = NULL;
static uint8_t*  s_gray_temp = NULL;
static int s_buf_width = 0;
static int s_buf_height = 0;

static void ensure_buffers(int width, int height) {
    if (width != s_buf_width || height != s_buf_height) {
        free(s_argb_temp);
        free(s_gray_temp);
        s_argb_temp = (uint32_t*)malloc(width * height * sizeof(uint32_t));
        s_gray_temp = (uint8_t*)malloc(width * height);
        s_buf_width = width;
        s_buf_height = height;
        LOGI("Reallocated scratch buffers: %dx%d", width, height);
    }
}


JNIEXPORT void JNICALL
Java_com_cod7001_accelerate_processing_NeonBridge_processYuvSobelNeon(
    JNIEnv* env, jclass clazz,
    jbyteArray j_y, jint y_stride,
    jbyteArray j_u, jint u_stride,
    jbyteArray j_v, jint v_stride,
    jint uv_pixel_stride,
    jintArray j_output,
    jint width, jint height,
    jint use_heavy)
{
    ensure_buffers(width, height);

    /* Pin Java arrays to avoid copying where possible */
    jbyte* y_data = (*env)->GetPrimitiveArrayCritical(env, j_y, NULL);
    jbyte* u_data = (*env)->GetPrimitiveArrayCritical(env, j_u, NULL);
    jbyte* v_data = (*env)->GetPrimitiveArrayCritical(env, j_v, NULL);
    jint*  out_data = (*env)->GetPrimitiveArrayCritical(env, j_output, NULL);

    if (!y_data || !u_data || !v_data || !out_data) {
        LOGE("Failed to pin arrays");
        if (y_data) (*env)->ReleasePrimitiveArrayCritical(env, j_y, y_data, 0);
        if (u_data) (*env)->ReleasePrimitiveArrayCritical(env, j_u, u_data, 0);
        if (v_data) (*env)->ReleasePrimitiveArrayCritical(env, j_v, v_data, 0);
        if (out_data) (*env)->ReleasePrimitiveArrayCritical(env, j_output, out_data, 0);
        return;
    }

    process_yuv_sobel_neon(
        (const uint8_t*)y_data, y_stride,
        (const uint8_t*)u_data, u_stride,
        (const uint8_t*)v_data, v_stride,
        uv_pixel_stride,
        (uint32_t*)out_data,
        s_argb_temp,
        s_gray_temp,
        width, height,
        (int)use_heavy
    );

    (*env)->ReleasePrimitiveArrayCritical(env, j_output, out_data, 0);
    (*env)->ReleasePrimitiveArrayCritical(env, j_v, v_data, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, j_u, u_data, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, j_y, y_data, JNI_ABORT);
}


/*
 * ARGB Bitmap → Sobel pipeline (alternative entry point).
 *
 * Java signature:
 *   native fun processBitmapSobelNeon(
 *       inputPixels: IntArray,
 *       outputPixels: IntArray,
 *       width: Int, height: Int
 *   )
 */
JNIEXPORT void JNICALL
Java_com_cod7001_accelerate_processing_NeonBridge_processBitmapSobelNeon(
    JNIEnv* env, jclass clazz,
    jintArray j_input,
    jintArray j_output,
    jint width, jint height)
{
    int num_pixels = width * height;

    /* Ensure grayscale scratch buffer */
    if (width != s_buf_width || height != s_buf_height) {
        free(s_gray_temp);
        s_gray_temp = (uint8_t*)malloc(num_pixels);
        s_buf_width = width;
        s_buf_height = height;
    }

    jint* in_data  = (*env)->GetPrimitiveArrayCritical(env, j_input, NULL);
    jint* out_data = (*env)->GetPrimitiveArrayCritical(env, j_output, NULL);

    if (!in_data || !out_data) {
        if (in_data) (*env)->ReleasePrimitiveArrayCritical(env, j_input, in_data, JNI_ABORT);
        if (out_data) (*env)->ReleasePrimitiveArrayCritical(env, j_output, out_data, 0);
        return;
    }

    /* Grayscale → Sobel */
    argb_to_gray_neon((const uint32_t*)in_data, s_gray_temp, num_pixels);
    sobel_edge_neon(s_gray_temp, (uint32_t*)out_data, width, height);

    (*env)->ReleasePrimitiveArrayCritical(env, j_output, out_data, 0);
    (*env)->ReleasePrimitiveArrayCritical(env, j_input, in_data, JNI_ABORT);
}


/*
 * Check NEON availability at runtime.
 */
JNIEXPORT jboolean JNICALL
Java_com_cod7001_accelerate_processing_NeonBridge_isNeonAvailable(
    JNIEnv* env, jclass clazz)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}


/*
 * YUV → Grayscale ONLY (no Sobel) — used by Hybrid mode.
 * SIMD does the conversion, then GPU does the Sobel.
 *
 * Java signature:
 *   native fun processYuvToGrayNeon(
 *       yPlane: ByteArray, yStride: Int,
 *       uPlane: ByteArray, uStride: Int,
 *       vPlane: ByteArray, vStride: Int,
 *       uvPixelStride: Int,
 *       outputGray: IntArray,   // 1 int per pixel (gray value 0-255)
 *       width: Int, height: Int
 *   )
 */
JNIEXPORT void JNICALL
Java_com_cod7001_accelerate_processing_NeonBridge_processYuvToGrayNeon(
    JNIEnv* env, jclass clazz,
    jbyteArray j_y, jint y_stride,
    jbyteArray j_u, jint u_stride,
    jbyteArray j_v, jint v_stride,
    jint uv_pixel_stride,
    jintArray j_output,
    jint width, jint height)
{
    ensure_buffers(width, height);

    jbyte* y_data = (*env)->GetPrimitiveArrayCritical(env, j_y, NULL);
    jbyte* u_data = (*env)->GetPrimitiveArrayCritical(env, j_u, NULL);
    jbyte* v_data = (*env)->GetPrimitiveArrayCritical(env, j_v, NULL);
    jint*  out_data = (*env)->GetPrimitiveArrayCritical(env, j_output, NULL);

    if (!y_data || !u_data || !v_data || !out_data) {
        if (y_data) (*env)->ReleasePrimitiveArrayCritical(env, j_y, y_data, 0);
        if (u_data) (*env)->ReleasePrimitiveArrayCritical(env, j_u, u_data, 0);
        if (v_data) (*env)->ReleasePrimitiveArrayCritical(env, j_v, v_data, 0);
        if (out_data) (*env)->ReleasePrimitiveArrayCritical(env, j_output, out_data, 0);
        return;
    }

    /* Step 1: YUV → ARGB */
    yuv420_to_argb_neon(
        (const uint8_t*)y_data, y_stride,
        (const uint8_t*)u_data, u_stride,
        (const uint8_t*)v_data, v_stride,
        uv_pixel_stride,
        s_argb_temp, width, height
    );

    /* Step 2: ARGB → Grayscale */
    argb_to_gray_neon(s_argb_temp, s_gray_temp, width * height);

    /* Step 3: Copy gray values to output as ints (1 int per pixel) */
    for (int i = 0; i < width * height; i++) {
        out_data[i] = (jint)s_gray_temp[i];
    }

    (*env)->ReleasePrimitiveArrayCritical(env, j_output, out_data, 0);
    (*env)->ReleasePrimitiveArrayCritical(env, j_v, v_data, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, j_u, u_data, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, j_y, y_data, JNI_ABORT);
}


/*
 * YUV → Grayscale (packed bytes, 1 byte per pixel) — used by Hybrid mode.
 * 4× less output bandwidth than the IntArray variant, which matters because
 * the GPU stage uploads this buffer every frame.
 *
 * Java signature:
 *   native fun processYuvToGrayBytesNeon(
 *       yPlane: ByteArray, yStride: Int,
 *       uPlane: ByteArray, uStride: Int,
 *       vPlane: ByteArray, vStride: Int,
 *       uvPixelStride: Int,
 *       outputGray: ByteArray,   // width*height bytes
 *       width: Int, height: Int
 *   )
 */
JNIEXPORT void JNICALL
Java_com_cod7001_accelerate_processing_NeonBridge_processYuvToGrayBytesNeon(
    JNIEnv* env, jclass clazz,
    jbyteArray j_y, jint y_stride,
    jbyteArray j_u, jint u_stride,
    jbyteArray j_v, jint v_stride,
    jint uv_pixel_stride,
    jbyteArray j_output,
    jint width, jint height)
{
    ensure_buffers(width, height);

    jbyte* y_data   = (*env)->GetPrimitiveArrayCritical(env, j_y, NULL);
    jbyte* u_data   = (*env)->GetPrimitiveArrayCritical(env, j_u, NULL);
    jbyte* v_data   = (*env)->GetPrimitiveArrayCritical(env, j_v, NULL);
    jbyte* out_data = (*env)->GetPrimitiveArrayCritical(env, j_output, NULL);

    if (!y_data || !u_data || !v_data || !out_data) {
        if (y_data)   (*env)->ReleasePrimitiveArrayCritical(env, j_y, y_data, 0);
        if (u_data)   (*env)->ReleasePrimitiveArrayCritical(env, j_u, u_data, 0);
        if (v_data)   (*env)->ReleasePrimitiveArrayCritical(env, j_v, v_data, 0);
        if (out_data) (*env)->ReleasePrimitiveArrayCritical(env, j_output, out_data, 0);
        return;
    }

    yuv420_to_argb_neon(
        (const uint8_t*)y_data, y_stride,
        (const uint8_t*)u_data, u_stride,
        (const uint8_t*)v_data, v_stride,
        uv_pixel_stride,
        s_argb_temp, width, height
    );
    argb_to_gray_neon(s_argb_temp, s_gray_temp, width * height);

    /* Direct memcpy into the ByteArray — no per-element widening */
    memcpy(out_data, s_gray_temp, (size_t)(width * height));

    (*env)->ReleasePrimitiveArrayCritical(env, j_output, out_data, 0);
    (*env)->ReleasePrimitiveArrayCritical(env, j_v, v_data, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, j_u, u_data, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, j_y, y_data, JNI_ABORT);
}
