package com.kf7mxe.prescent.utils

import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import com.lightningkite.kiteui.views.AndroidAppContext

private fun hapticEffect(intensity: HapticIntensity): Pair<Long, Int> = when (intensity) {
    HapticIntensity.Light   -> 20L  to 80
    HapticIntensity.Medium  -> 40L  to 160
    HapticIntensity.Heavy   -> 80L  to 255
}

actual fun performHapticFeedback(intensity: HapticIntensity) {
    val ctx = AndroidAppContext.applicationCtx
    val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        val vm = ctx.getSystemService(VibratorManager::class.java)
        vm.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        ctx.getSystemService(Vibrator::class.java)
    } ?: return

    val (duration, amplitude) = hapticEffect(intensity)

    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
        vibrator.vibrate(VibrationEffect.createOneShot(duration, amplitude))
    } else {
        @Suppress("DEPRECATION")
        vibrator.vibrate(duration)
    }
}

private val shutterSound by lazy { android.media.MediaActionSound().apply { load(android.media.MediaActionSound.SHUTTER_CLICK) } }

actual fun playShutterSound() = shutterSound.play(android.media.MediaActionSound.SHUTTER_CLICK)

actual fun openAppSettings() {
    val activity = AndroidAppContext.activityCtx ?: return
    activity.startActivity(
        android.content.Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS)
            .setData(android.net.Uri.fromParts("package", activity.packageName, null))
    )
}

actual fun setNightVision(on: Boolean) {
    val root = AndroidAppContext.activityCtx?.window?.decorView ?: return
    if (!on) return root.setLayerType(android.view.View.LAYER_TYPE_NONE, null)
    // Claude: every colour becomes its brightness, drawn in red at 70% so the screen also dims
    val red = android.graphics.ColorMatrix(floatArrayOf(
        0.21f, 0.5f, 0.07f, 0f, 0f,
        0f, 0f, 0f, 0f, 0f,
        0f, 0f, 0f, 0f, 0f,
        0f, 0f, 0f, 1f, 0f,
    ))
    root.setLayerType(android.view.View.LAYER_TYPE_HARDWARE, android.graphics.Paint().apply {
        colorFilter = android.graphics.ColorMatrixColorFilter(red)
    })
}
