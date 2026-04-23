
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define USE_NEON 1
#else
#define USE_NEON 0
#endif

void yuv420_to_argb_neon(
    const uint8_t* y_plane, int y_stride,
    const uint8_t* u_plane, int u_stride,
    const uint8_t* v_plane, int v_stride,
    int uv_pixel_stride,
    uint32_t* argb_out,
    int width, int height)
{
#if USE_NEON
    for (int row = 0; row < height; row++) {
        const uint8_t* y_row = y_plane + row * y_stride;
        const uint8_t* u_row = u_plane + (row >> 1) * u_stride;
        const uint8_t* v_row = v_plane + (row >> 1) * v_stride;
        uint32_t* out_row = argb_out + row * width;

        int col = 0;

        /* NEON path: 8 pixels per iteration */
        for (; col + 7 < width; col += 8) {
            /* Load 8 Y values */
            uint8x8_t y8 = vld1_u8(y_row + col);

            /* Load 4 U and 4 V values (chroma is half horizontal res) */
            uint8_t u_vals[4], v_vals[4];
            int uv_base = (col >> 1);
            if (uv_pixel_stride == 1) {
                /* Planar: U and V are contiguous */
                u_vals[0] = u_row[uv_base + 0];
                u_vals[1] = u_row[uv_base + 1];
                u_vals[2] = u_row[uv_base + 2];
                u_vals[3] = u_row[uv_base + 3];
                v_vals[0] = v_row[uv_base + 0];
                v_vals[1] = v_row[uv_base + 1];
                v_vals[2] = v_row[uv_base + 2];
                v_vals[3] = v_row[uv_base + 3];
            } else {
                /* Interleaved (NV12/NV21 style): pixel_stride == 2 */
                for (int i = 0; i < 4; i++) {
                    u_vals[i] = u_row[(uv_base + i) * uv_pixel_stride];
                    v_vals[i] = v_row[(uv_base + i) * uv_pixel_stride];
                }
            }

            /* Duplicate each chroma sample to 2 pixels (4→8) */
            uint8_t u8[8], v8[8];
            for (int i = 0; i < 4; i++) {
                u8[i * 2] = u8[i * 2 + 1] = u_vals[i];
                v8[i * 2] = v8[i * 2 + 1] = v_vals[i];
            }

            /* Widen to 16-bit for arithmetic */
            int16x8_t yy = vreinterpretq_s16_u16(vmovl_u8(y8));
            int16x8_t uu = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(u8)));
            int16x8_t vv = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(v8)));

            /* Center chroma: subtract 128 */
            int16x8_t c128 = vdupq_n_s16(128);
            uu = vsubq_s16(uu, c128);
            vv = vsubq_s16(vv, c128);

            int16x8_t r16 = vaddq_s16(yy, vshrq_n_s16(vmulq_n_s16(vv, 175), 7));
            int16x8_t g16 = vsubq_s16(yy, vshrq_n_s16(
                vaddq_s16(vmulq_n_s16(vv, 89), vmulq_n_s16(uu, 43)), 7));
            int16x8_t b16 = vaddq_s16(yy, vshrq_n_s16(vmulq_n_s16(uu, 222), 7));

            /* Clamp to [0, 255] */
            uint8x8_t r8 = vqmovun_s16(r16);
            uint8x8_t g8_out = vqmovun_s16(g16);
            uint8x8_t b8 = vqmovun_s16(b16);
            uint8x8_t a8 = vdup_n_u8(255);

            uint8x8x4_t rgba;
            rgba.val[0] = b8;       /* byte 0: Blue  */
            rgba.val[1] = g8_out;   /* byte 1: Green */
            rgba.val[2] = r8;       /* byte 2: Red   */
            rgba.val[3] = a8;       /* byte 3: Alpha */
            vst4_u8((uint8_t*)(out_row + col), rgba);
        }

        /* Scalar tail */
        for (; col < width; col++) {
            int yVal = y_row[col];
            int uvIdx = (col >> 1) * uv_pixel_stride;
            int uVal = (int)u_row[uvIdx] - 128;
            int vVal = (int)v_row[uvIdx] - 128;

            int r = yVal + (351 * vVal >> 8);
            int g = yVal - ((179 * vVal + 86 * uVal) >> 8);
            int b = yVal + (443 * uVal >> 8);

            if (r < 0) r = 0; else if (r > 255) r = 255;
            if (g < 0) g = 0; else if (g > 255) g = 255;
            if (b < 0) b = 0; else if (b > 255) b = 255;

            out_row[col] = (0xFFu << 24) | ((uint32_t)r << 16) |
                           ((uint32_t)g << 8) | (uint32_t)b;
        }
    }

#else
    /* Scalar fallback for x86 emulator */
    for (int row = 0; row < height; row++) {
        const uint8_t* y_row = y_plane + row * y_stride;
        const uint8_t* u_row = u_plane + (row >> 1) * u_stride;
        const uint8_t* v_row = v_plane + (row >> 1) * v_stride;
        uint32_t* out_row = argb_out + row * width;

        for (int col = 0; col < width; col++) {
            int yVal = y_row[col];
            int uvIdx = (col >> 1) * uv_pixel_stride;
            int uVal = (int)u_row[uvIdx] - 128;
            int vVal = (int)v_row[uvIdx] - 128;

            int r = yVal + (351 * vVal >> 8);
            int g = yVal - ((179 * vVal + 86 * uVal) >> 8);
            int b = yVal + (443 * uVal >> 8);

            if (r < 0) r = 0; else if (r > 255) r = 255;
            if (g < 0) g = 0; else if (g > 255) g = 255;
            if (b < 0) b = 0; else if (b > 255) b = 255;

            out_row[col] = (0xFFu << 24) | ((uint32_t)r << 16) |
                           ((uint32_t)g << 8) | (uint32_t)b;
        }
    }
#endif
}

void argb_to_gray_neon(
    const uint32_t* argb_in,
    uint8_t* gray_out,
    int num_pixels)
{
#if USE_NEON
    const uint8_t* src = (const uint8_t*)argb_in;
    int i = 0;

    for (; i + 15 < num_pixels; i += 16) {
        /* Load 16 pixels (64 bytes → 4×16 channels) */
        uint8x16x4_t rgba = vld4q_u8(src + i * 4);
        /* Memory layout [B,G,R,A]: val[0]=B, val[1]=G, val[2]=R, val[3]=A */

        /* Widen to 16-bit and compute luminance in two halves (8+8) */
        uint16x8_t b_lo = vmovl_u8(vget_low_u8(rgba.val[0]));
        uint16x8_t g_lo = vmovl_u8(vget_low_u8(rgba.val[1]));
        uint16x8_t r_lo = vmovl_u8(vget_low_u8(rgba.val[2]));

        uint16x8_t b_hi = vmovl_u8(vget_high_u8(rgba.val[0]));
        uint16x8_t g_hi = vmovl_u8(vget_high_u8(rgba.val[1]));
        uint16x8_t r_hi = vmovl_u8(vget_high_u8(rgba.val[2]));

        /* gray = (77*R + 150*G + 29*B) >> 8 */
        uint16x8_t lum_lo = vmulq_n_u16(r_lo, 77);
        lum_lo = vmlaq_n_u16(lum_lo, g_lo, 150);
        lum_lo = vmlaq_n_u16(lum_lo, b_lo, 29);

        uint16x8_t lum_hi = vmulq_n_u16(r_hi, 77);
        lum_hi = vmlaq_n_u16(lum_hi, g_hi, 150);
        lum_hi = vmlaq_n_u16(lum_hi, b_hi, 29);

        /* Shift right by 8 and narrow to uint8 */
        uint8x8_t gray_lo = vshrn_n_u16(lum_lo, 8);
        uint8x8_t gray_hi = vshrn_n_u16(lum_hi, 8);

        vst1_u8(gray_out + i,     gray_lo);
        vst1_u8(gray_out + i + 8, gray_hi);
    }

    /* Scalar tail */
    for (; i < num_pixels; i++) {
        const uint8_t* px = (const uint8_t*)(argb_in + i);
        /* px[0]=B, px[1]=G, px[2]=R */
        gray_out[i] = (uint8_t)((77 * px[2] + 150 * px[1] + 29 * px[0]) >> 8);
    }

#else
    /* Scalar fallback */
    for (int i = 0; i < num_pixels; i++) {
        const uint8_t* px = (const uint8_t*)(argb_in + i);
        gray_out[i] = (uint8_t)((77 * px[2] + 150 * px[1] + 29 * px[0]) >> 8);
    }
#endif
}


void sobel_edge_neon(
    const uint8_t* gray_in,
    uint32_t* argb_out,
    int width, int height)
{
    /* Clear top and bottom rows to black */
    memset(argb_out, 0, width * sizeof(uint32_t));
    memset(argb_out + (height - 1) * width, 0, width * sizeof(uint32_t));

    /* Clear left and right columns */
    for (int y = 0; y < height; y++) {
        argb_out[y * width] = 0xFF000000u;
        argb_out[y * width + width - 1] = 0xFF000000u;
    }

#if USE_NEON
    for (int y = 1; y < height - 1; y++) {
        const uint8_t* row_above = gray_in + (y - 1) * width;
        const uint8_t* row_curr  = gray_in + y * width;
        const uint8_t* row_below = gray_in + (y + 1) * width;
        uint32_t* out_row = argb_out + y * width;

        int x = 1;

        /* NEON: process 8 pixels per iteration */
        for (; x + 8 < width - 1; x += 8) {
            /* Load row above: positions [x-1], [x], [x+1] shifted */
            uint16x8_t a_l = vmovl_u8(vld1_u8(row_above + x - 1));  /* [x-1..x+6] */
            uint16x8_t a_m = vmovl_u8(vld1_u8(row_above + x));      /* [x..x+7]   */
            uint16x8_t a_r = vmovl_u8(vld1_u8(row_above + x + 1));  /* [x+1..x+8] */

            /* Load current row */
            uint16x8_t c_l = vmovl_u8(vld1_u8(row_curr + x - 1));
            uint16x8_t c_r = vmovl_u8(vld1_u8(row_curr + x + 1));

            /* Load row below */
            uint16x8_t b_l = vmovl_u8(vld1_u8(row_below + x - 1));
            uint16x8_t b_m = vmovl_u8(vld1_u8(row_below + x));
            uint16x8_t b_r = vmovl_u8(vld1_u8(row_below + x + 1));

            int16x8_t gx_pos = vreinterpretq_s16_u16(
                vaddq_u16(vaddq_u16(a_r, b_r), vshlq_n_u16(c_r, 1)));
            int16x8_t gx_neg = vreinterpretq_s16_u16(
                vaddq_u16(vaddq_u16(a_l, b_l), vshlq_n_u16(c_l, 1)));
            int16x8_t gx = vsubq_s16(gx_pos, gx_neg);


            int16x8_t gy_pos = vreinterpretq_s16_u16(
                vaddq_u16(vaddq_u16(b_l, b_r), vshlq_n_u16(b_m, 1)));
            int16x8_t gy_neg = vreinterpretq_s16_u16(
                vaddq_u16(vaddq_u16(a_l, a_r), vshlq_n_u16(a_m, 1)));
            int16x8_t gy = vsubq_s16(gy_pos, gy_neg);

            /* Magnitude = |Gx| + |Gy|, clamped to [0, 255] */
            int16x8_t abs_gx = vabsq_s16(gx);
            int16x8_t abs_gy = vabsq_s16(gy);
            int16x8_t mag16 = vaddq_s16(abs_gx, abs_gy);

            /* Clamp to 255 and narrow */
            uint8x8_t mag8 = vqmovun_s16(vminq_s16(mag16, vdupq_n_s16(255)));

            /* Write as grayscale: [B,G,R,A] = [mag,mag,mag,0xFF] → 0xFF_mag_mag_mag */
            uint8x8_t alpha = vdup_n_u8(255);
            uint8x8x4_t out_rgba;
            out_rgba.val[0] = mag8;   /* B (same as G,R for grayscale) */
            out_rgba.val[1] = mag8;   /* G */
            out_rgba.val[2] = mag8;   /* R */
            out_rgba.val[3] = alpha;  /* A */
            vst4_u8((uint8_t*)(out_row + x), out_rgba);
        }

        /* Scalar tail */
        for (; x < width - 1; x++) {
            int a = row_above[x - 1], b = row_above[x], c = row_above[x + 1];
            int d = row_curr[x - 1],                     f = row_curr[x + 1];
            int g = row_below[x - 1], h = row_below[x], ii = row_below[x + 1];

            int gx_val = (c + 2 * f + ii) - (a + 2 * d + g);
            int gy_val = (g + 2 * h + ii) - (a + 2 * b + c);
            int mag = abs(gx_val) + abs(gy_val);
            if (mag > 255) mag = 255;

            out_row[x] = (0xFFu << 24) | ((uint32_t)mag << 16) |
                         ((uint32_t)mag << 8) | (uint32_t)mag;
        }
    }

#else
    /* Scalar fallback for x86 */
    for (int y = 1; y < height - 1; y++) {
        const uint8_t* row_above = gray_in + (y - 1) * width;
        const uint8_t* row_curr  = gray_in + y * width;
        const uint8_t* row_below = gray_in + (y + 1) * width;
        uint32_t* out_row = argb_out + y * width;

        for (int x = 1; x < width - 1; x++) {
            int a = row_above[x-1], b = row_above[x], c = row_above[x+1];
            int d = row_curr[x-1],                     f = row_curr[x+1];
            int g = row_below[x-1], h = row_below[x], ii = row_below[x+1];

            int gx_val = (c + 2*f + ii) - (a + 2*d + g);
            int gy_val = (g + 2*h + ii) - (a + 2*b + c);
            int mag = abs(gx_val) + abs(gy_val);
            if (mag > 255) mag = 255;

            out_row[x] = (0xFFu << 24) | ((uint32_t)mag << 16) |
                         ((uint32_t)mag << 8) | (uint32_t)mag;
        }
    }
#endif
}

/* Persistent horizontal-pass scratch (resized lazily) */
static uint16_t* s_blur_htmp = NULL;
static int       s_blur_htmp_px = 0;

static void ensure_blur_htmp(int pixels) {
    if (s_blur_htmp_px < pixels) {
        free(s_blur_htmp);
        s_blur_htmp = (uint16_t*)malloc((size_t)pixels * sizeof(uint16_t));
        s_blur_htmp_px = pixels;
    }
}

void gaussian_blur_5x5(
    const uint8_t* gray_in,
    uint8_t* gray_out,
    int width, int height)
{
    /* Border 2px on all sides: pass-through from input (matches scalar semantics). */
    memcpy(gray_out, gray_in, (size_t)width * height);

#if USE_NEON
    ensure_blur_htmp(width * height);
    uint16_t* htmp = s_blur_htmp;

    /* ── Horizontal pass: uint8 → uint16, only interior columns x∈[2, width-3] ── */
    for (int y = 0; y < height; y++) {
        const uint8_t* row = gray_in + y * width;
        uint16_t* tmp_row = htmp + y * width;

        int x = 2;
        /* NEON: 8 pixels/iteration. Writes tmp_row[x..x+7]; last NEON x satisfies x+7 ≤ width-3. */
        for (; x + 7 < width - 2; x += 8) {
            uint16x8_t p_m2 = vmovl_u8(vld1_u8(row + x - 2));
            uint16x8_t p_m1 = vmovl_u8(vld1_u8(row + x - 1));
            uint16x8_t p_0  = vmovl_u8(vld1_u8(row + x    ));
            uint16x8_t p_p1 = vmovl_u8(vld1_u8(row + x + 1));
            uint16x8_t p_p2 = vmovl_u8(vld1_u8(row + x + 2));

            /* sum = 1·p_m2 + 4·p_m1 + 6·p_0 + 4·p_p1 + 1·p_p2  (max 16·255 = 4080) */
            uint16x8_t sum = p_m2;
            sum = vmlaq_n_u16(sum, p_m1, 4);
            sum = vmlaq_n_u16(sum, p_0,  6);
            sum = vmlaq_n_u16(sum, p_p1, 4);
            sum = vaddq_u16(sum, p_p2);

            vst1q_u16(tmp_row + x, sum);
        }

        /* Scalar tail for interior cols */
        for (; x < width - 2; x++) {
            int s = row[x-2] + 4*row[x-1] + 6*row[x] + 4*row[x+1] + row[x+2];
            tmp_row[x] = (uint16_t)s;
        }
        /* Border cols (x=0,1,width-2,width-1) in tmp_row are never read by the vertical pass */
    }

    /* ── Vertical pass: uint16 → uint8 (with >> 8), only interior pixels ── */
    for (int y = 2; y < height - 2; y++) {
        const uint16_t* r_m2 = htmp + (y - 2) * width;
        const uint16_t* r_m1 = htmp + (y - 1) * width;
        const uint16_t* r_0  = htmp + y * width;
        const uint16_t* r_p1 = htmp + (y + 1) * width;
        const uint16_t* r_p2 = htmp + (y + 2) * width;
        uint8_t* out_row = gray_out + y * width;

        int x = 2;
        /* NEON: 8 pixels/iteration, writes out_row[x..x+7] inside interior */
        for (; x + 7 < width - 2; x += 8) {
            uint16x8_t v_m2 = vld1q_u16(r_m2 + x);
            uint16x8_t v_m1 = vld1q_u16(r_m1 + x);
            uint16x8_t v_0  = vld1q_u16(r_0  + x);
            uint16x8_t v_p1 = vld1q_u16(r_p1 + x);
            uint16x8_t v_p2 = vld1q_u16(r_p2 + x);

            /* sum = 1·v_m2 + 4·v_m1 + 6·v_0 + 4·v_p1 + 1·v_p2  (max 16·4080 = 65280, fits u16) */
            uint16x8_t sum = v_m2;
            sum = vmlaq_n_u16(sum, v_m1, 4);
            sum = vmlaq_n_u16(sum, v_0,  6);
            sum = vmlaq_n_u16(sum, v_p1, 4);
            sum = vaddq_u16(sum, v_p2);

            /* /256 and narrow to uint8 */
            vst1_u8(out_row + x, vshrn_n_u16(sum, 8));
        }

        /* Scalar tail */
        for (; x < width - 2; x++) {
            int s = r_m2[x] + 4*r_m1[x] + 6*r_0[x] + 4*r_p1[x] + r_p2[x];
            out_row[x] = (uint8_t)(s >> 8);
        }
    }

#else
    /* Scalar fallback (x86 emulator): still separable */
    uint16_t* htmp = (uint16_t*)malloc((size_t)width * height * sizeof(uint16_t));

    for (int y = 0; y < height; y++) {
        const uint8_t* row = gray_in + y * width;
        uint16_t* tmp_row = htmp + y * width;
        for (int x = 2; x < width - 2; x++) {
            int s = row[x-2] + 4*row[x-1] + 6*row[x] + 4*row[x+1] + row[x+2];
            tmp_row[x] = (uint16_t)s;
        }
    }

    for (int y = 2; y < height - 2; y++) {
        const uint16_t* r_m2 = htmp + (y - 2) * width;
        const uint16_t* r_m1 = htmp + (y - 1) * width;
        const uint16_t* r_0  = htmp + y * width;
        const uint16_t* r_p1 = htmp + (y + 1) * width;
        const uint16_t* r_p2 = htmp + (y + 2) * width;
        uint8_t* out_row = gray_out + y * width;
        for (int x = 2; x < width - 2; x++) {
            int s = r_m2[x] + 4*r_m1[x] + 6*r_0[x] + 4*r_p1[x] + r_p2[x];
            out_row[x] = (uint8_t)(s >> 8);
        }
    }

    free(htmp);
#endif
}


/* 4b. Bilateral 5×5 filter (edge-preserving smoothing)
 */

static const int BILATERAL_SPATIAL_5x5[25] = {
     1,  4,  6,  4,  1,
     4, 16, 24, 16,  4,
     6, 24, 36, 24,  6,
     4, 16, 24, 16,  4,
     1,  4,  6,  4,  1
};

static uint8_t s_range_lut[256];
static int s_range_lut_ready = 0;

static void ensure_range_lut(void) {
    if (s_range_lut_ready) return;
    /* σ = 32  ⇒  denom = 2σ² = 2048 */
    const double denom = 2.0 * 32.0 * 32.0;
    for (int d = 0; d < 256; d++) {
        double v = 255.0 * exp(-((double)d * (double)d) / denom);
        int iv = (int)(v + 0.5);
        if (iv < 0) iv = 0;
        if (iv > 255) iv = 255;
        s_range_lut[d] = (uint8_t)iv;
    }
    s_range_lut_ready = 1;
}

void bilateral_5x5(
    const uint8_t* gray_in,
    uint8_t* gray_out,
    int width, int height)
{
    ensure_range_lut();

    /* Border 2px on all sides: pass-through from input. */
    memcpy(gray_out, gray_in, (size_t)width * height);

    for (int y = 2; y < height - 2; y++) {
        for (int x = 2; x < width - 2; x++) {
            int center = gray_in[y * width + x];
            int sum = 0;
            int wsum = 0;
            int si = 0;

            for (int dy = -2; dy <= 2; dy++) {
                const uint8_t* row = gray_in + (y + dy) * width;
                for (int dx = -2; dx <= 2; dx++) {
                    int px = row[x + dx];
                    int d = px - center;
                    if (d < 0) d = -d;
                    int wr = s_range_lut[d];
                    int ws = BILATERAL_SPATIAL_5x5[si++];
                    int w = ws * wr;
                    sum += w * px;
                    wsum += w;
                }
            }

            /* wsum is always ≥ 36·255 = 9180, never zero. */
            gray_out[y * width + x] = (uint8_t)(sum / wsum);
        }
    }
}


/* ═══════════════════════════════════════════════════════════════
 *  5. Threshold (on Sobel output — binary edge map)
 *
 *  NEON processes 16 pixels per iteration.
 *  Any pixel with magnitude > threshold → 255 (white)
 *  Otherwise → 0 (black)
 * ═══════════════════════════════════════════════════════════════ */

void threshold_neon(
    uint32_t* argb_buf,
    int num_pixels,
    uint8_t thresh)
{
#if USE_NEON
    uint8_t* buf = (uint8_t*)argb_buf;
    uint8x16_t vthresh = vdupq_n_u8(thresh);
    uint8x16_t v255 = vdupq_n_u8(255);
    uint8x16_t vzero = vdupq_n_u8(0);

    int i = 0;
    /* Process 16 pixels (64 bytes) at a time */
    for (; i + 15 < num_pixels; i += 16) {
        uint8_t* p = buf + i * 4;
        /* Load 16 BGRA pixels */
        uint8x16x4_t px = vld4q_u8(p);
        /* Use the B channel (same as G,R for grayscale) for comparison */
        uint8x16_t mag = px.val[0];
        /* Compare: mag > thresh? */
        uint8x16_t mask = vcgtq_u8(mag, vthresh);
        /* Select 255 or 0 */
        uint8x16_t result = vbslq_u8(mask, v255, vzero);
        /* Write back all channels */
        px.val[0] = result;  /* B */
        px.val[1] = result;  /* G */
        px.val[2] = result;  /* R */
        /* val[3] alpha stays 255 */
        vst4q_u8(p, px);
    }

    /* Scalar tail */
    for (; i < num_pixels; i++) {
        uint8_t* p = buf + i * 4;
        uint8_t mag = p[0];
        uint8_t val = (mag > thresh) ? 255 : 0;
        p[0] = p[1] = p[2] = val;
    }
#else
    uint8_t* buf = (uint8_t*)argb_buf;
    for (int i = 0; i < num_pixels; i++) {
        uint8_t* p = buf + i * 4;
        uint8_t mag = p[0];
        uint8_t val = (mag > thresh) ? 255 : 0;
        p[0] = p[1] = p[2] = val;
    }
#endif
}


/* ═══════════════════════════════════════════════════════════════
 *  6. Combined pipeline with kernel selection:
 *     Light: YUV → ARGB → Grayscale → Sobel
 *     Heavy: YUV → ARGB → Grayscale → Gaussian 5×5 → Sobel → Threshold
 * ═══════════════════════════════════════════════════════════════ */

void process_yuv_sobel_neon(
    const uint8_t* y_plane, int y_stride,
    const uint8_t* u_plane, int u_stride,
    const uint8_t* v_plane, int v_stride,
    int uv_pixel_stride,
    uint32_t* argb_out,
    uint32_t* argb_temp,
    uint8_t* gray_temp,
    int width, int height,
    int use_heavy)
{
    /* Step 1: YUV → ARGB */
    yuv420_to_argb_neon(y_plane, y_stride, u_plane, u_stride,
                        v_plane, v_stride, uv_pixel_stride,
                        argb_temp, width, height);

    /* Step 2: ARGB → Grayscale */
    argb_to_gray_neon(argb_temp, gray_temp, width * height);

    if (use_heavy) {
        /* Heavy: Bilateral 5×5 → Sobel → Threshold.
         * The bilateral step is intentionally scalar (range-LUT gather
         * does not vectorize on NEON) — see bilateral_5x5 above. */
        uint8_t* filtered = (uint8_t*)argb_temp;
        bilateral_5x5(gray_temp, filtered, width, height);
        sobel_edge_neon(filtered, argb_out, width, height);
        threshold_neon(argb_out, width * height, 50);
    } else {
        /* Light: Sobel only */
        sobel_edge_neon(gray_temp, argb_out, width, height);
    }
}
