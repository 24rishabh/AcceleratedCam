#pragma once
#include <cstdint>
#include <android/log.h>

#define LOG_TAG "AccelCam"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)

enum class ExecMode : int {
    BASELINE = 0,
    SIMD     = 1,
    GPU      = 2,
    HYBRID   = 3,
};

struct FrameMetrics {
    double  processingMs;
    double  e2eMs;
    float   fps;
    int     modeUsed;
    float   thermalCelsius;
};