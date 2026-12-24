package com.kf7mxe.prescent.views

import android.app.Activity
import android.content.Intent
import android.graphics.BitmapFactory
import android.util.Log
import com.kf7mxe.prescent.MainActivity
import com.lightningkite.kiteui.views.AndroidAppContext
import java.io.File

actual fun deliverCapturedPhoto(path: String) {
    // Claude: only the activity started by the other app's request answers it, and only once
    val activity = AndroidAppContext.activityCtx as? MainActivity ?: return
    if (!activity.forCapture || activity.isFinishing) return
    val output = activity.captureOutput
    val result = try {
        if (output != null) {
            activity.contentResolver.openOutputStream(output)?.use { out -> File(path).inputStream().use { it.copyTo(out) } }
            Intent()
        } else {
            // Claude: the "data" bitmap travels through a Binder transaction capped near 1 MB, so keep it under ~320 px
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(path, bounds)
            val sample = maxOf(1, maxOf(bounds.outWidth, bounds.outHeight) / 160)
            Intent().putExtra("data", BitmapFactory.decodeFile(path, BitmapFactory.Options().apply { inSampleSize = sample }))
        }
    } catch (e: Exception) {
        Log.e("LaunchRequests", "Couldn't hand the photo back", e)
        null
    }
    activity.setResult(if (result != null) Activity.RESULT_OK else Activity.RESULT_CANCELED, result)
    captureRequested.value = false
    activity.finish()
}
