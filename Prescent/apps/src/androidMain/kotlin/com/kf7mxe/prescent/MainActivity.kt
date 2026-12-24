package com.kf7mxe.prescent

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import androidx.core.content.IntentCompat
import com.kf7mxe.prescent.views.CameraPage
import com.kf7mxe.prescent.views.captureRequested
import com.kf7mxe.prescent.views.launchMode
import android.util.Log
import com.lightningkite.kiteui.KiteUiActivity
import com.lightningkite.kiteui.ThrowableReporter
import com.lightningkite.kiteui.models.Theme
import com.lightningkite.kiteui.navigation.PageNavigator
import com.lightningkite.kiteui.printStackTrace2
import com.lightningkite.kiteui.reactive.*
import com.lightningkite.kiteui.views.*
import com.lightningkite.kiteui.views.direct.*
import com.lightningkite.lightningserver.*
import com.lightningkite.lightningserver.sessions.*
import com.lightningkite.reactive.context.*
import com.lightningkite.reactive.core.*
import com.lightningkite.reactive.extensions.*
import com.lightningkite.reactive.lensing.*
import com.lightningkite.readable.*
import com.lightningkite.services.data.*
import com.lightningkite.services.database.*
import com.lightningkite.services.files.*
import org.opencv.android.OpenCVLoader
import kotlin.uuid.Uuid

class MainActivity : KiteUiActivity() {
    // Claude: each activity has its own pages; a second one, opened by another app asking for a photo,
    // would otherwise replace the first one's
    val main = PageNavigator { AutoRoutes }
    val dialog = PageNavigator { AutoRoutes }

    companion object {
        init {
            // KiteUI 8.4 replaced the Throwable_report variable with a reporter registry; run once per process.
            ThrowableReporter.removeDefaultHandler()
            ThrowableReporter.global.register { ex, ctx ->
                ex.printStackTrace2()
//                Sentry.captureException(ex)
            }
        }
    }

    override val theme: ReactiveContext.() -> Theme
        get() = { appTheme() }

    override val mainNavigator: PageNavigator get() = main

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        codeCacheDir.setReadOnly()

        if (OpenCVLoader.initDebug()) {
            Log.d("OpenCV", "OpenCV loaded successfully")
        } else {
            Log.e("OpenCV", "OpenCV initialization failed")
        }

        kotlin.concurrent.thread(name = "cleanup") { com.kf7mxe.prescent.utils.cleanupOldFiles() }

        GlobalNavigator.main = main
        ProcessingService.watchBackgroundJobs(this)
        viewWriter.app(main, dialog)
    }

    /** Whether this activity was started by another app asking for a photo. */
    internal var forCapture = false

    /** Where the app that asked for a photo wants it written (`EXTRA_OUTPUT`), or `null` to get a thumbnail back instead. */
    internal var captureOutput: Uri? = null

    // Claude: KiteUiActivity.onCreate also passes the launch intent through here
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        intent.getStringExtra("mode")?.let { launchMode.value = it }
        if (intent.action == MediaStore.ACTION_IMAGE_CAPTURE) {
            forCapture = true
            captureOutput = IntentCompat.getParcelableExtra(intent, MediaStore.EXTRA_OUTPUT, Uri::class.java)
            captureRequested.value = true
        }
        val wantsCamera = launchMode.value != null || forCapture || intent.action == MediaStore.INTENT_ACTION_STILL_IMAGE_CAMERA
        if (wantsCamera && main.stack.value.lastOrNull() !is CameraPage) main.reset(CameraPage())
    }

    override fun onResume() {
        super.onResume()
        // Claude: a capture request runs in a second MainActivity; whichever is in front is the current one,
        // so an ordinary photo in the first never goes to the other app
        AndroidAppContext.activityCtx = this
        GlobalNavigator.main = main
        captureRequested.value = forCapture
    }

    override fun onDestroy() {
        if (forCapture) captureRequested.value = false
        super.onDestroy()
    }

    override fun onKeyDown(keyCode: Int, event: android.view.KeyEvent): Boolean {
        val volume = keyCode == android.view.KeyEvent.KEYCODE_VOLUME_UP || keyCode == android.view.KeyEvent.KEYCODE_VOLUME_DOWN
        if (volume && com.kf7mxe.prescent.views.cameraOpen) {
            // Claude: holding the button repeats the key; only the first press takes a photo
            if (event.repeatCount == 0) com.kf7mxe.prescent.views.volumeShutterPresses.value += 1
            return true
        }
        return super.onKeyDown(keyCode, event)
    }
}
