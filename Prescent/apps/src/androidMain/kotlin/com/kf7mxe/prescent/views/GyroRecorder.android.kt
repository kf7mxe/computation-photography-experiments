package com.kf7mxe.prescent.views

import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.SystemClock
import java.io.File
import java.util.concurrent.ConcurrentLinkedDeque

/**
 * Keeps the last few seconds of gyroscope readings while running, so a photo's shake can be written next to it
 * with [writeTrace] and later measured or undone (see [deblurByGyro]).
 */
internal class GyroRecorder(private val sensorManager: SensorManager) {
    private val samples = ConcurrentLinkedDeque<FloatArray>()
    // Claude: times are kept in microseconds since baseNs so they fit a float precisely enough
    private var baseNs = 0L
    private var listener: SensorEventListener? = null

    var running: Boolean
        get() = listener != null
        set(on) {
            if (on == running) return
            if (!on) {
                sensorManager.unregisterListener(listener)
                listener = null
                samples.clear()
                return
            }
            val sensor = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE) ?: return
            baseNs = SystemClock.elapsedRealtimeNanos()
            val l = object : SensorEventListener {
                override fun onSensorChanged(event: SensorEvent) {
                    samples.addLast(floatArrayOf((event.timestamp - baseNs) / 1e3f, event.values[0], event.values[1], event.values[2]))
                    while (samples.size > 4000) samples.pollFirst()
                }
                override fun onAccuracyChanged(sensor: Sensor, accuracy: Int) {}
            }
            sensorManager.registerListener(l, sensor, SensorManager.SENSOR_DELAY_FASTEST)
            listener = l
        }

    /**
     * Writes the readings around an exposure that started at [startNs] (camera clock) and lasted [exposureSeconds]
     * to [file], with what [deblurByGyro] needs to turn them into image motion.
     *
     * @param screenDegrees the display rotation the photo was taken at.
     * @param hfovDegrees the camera's horizontal field of view across the sensor's long side.
     * @param realtime whether the camera clock is the one the gyroscope uses.
     */
    fun writeTrace(file: File, startNs: Long, exposureSeconds: Double, screenDegrees: Int, hfovDegrees: Float, realtime: Boolean) {
        val startUs = (startNs - baseNs) / 1e3
        val endUs = startUs + exposureSeconds * 1e6
        val text = StringBuilder("start $startUs\nexposure $exposureSeconds\nscreen $screenDegrees\nhfov $hfovDegrees\nrealtime $realtime\n")
        for (s in samples) if (s[0] in startUs - 20_000..endUs + 20_000) text.append("${s[0]} ${s[1]} ${s[2]} ${s[3]}\n")
        file.writeText(text.toString())
    }
}

/** Returns the gyroscope trace file that belongs next to the photo at [photoPath]. */
internal fun gyroTraceFor(photoPath: String) = File(photoPath.substringBeforeLast('.') + ".gyro.txt")
