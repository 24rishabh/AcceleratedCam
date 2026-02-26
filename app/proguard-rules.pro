-keep class com.accel.cam.processing.NativeProcessor {
    native <methods>;
    void initNative();
    void destroyNative();
    void setModeNative(int);
    double[] processFrameNative(byte[], int, int, int, long, android.graphics.Bitmap);
}