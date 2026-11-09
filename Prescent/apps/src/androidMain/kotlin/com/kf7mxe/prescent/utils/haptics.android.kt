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
