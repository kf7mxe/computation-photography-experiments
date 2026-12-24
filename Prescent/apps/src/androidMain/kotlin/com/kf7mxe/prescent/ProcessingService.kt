package com.kf7mxe.prescent

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.Build
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import kotlin.concurrent.thread
import com.kf7mxe.prescent.views.backgroundJobs
import com.kf7mxe.prescent.views.newestSavedMedia
import com.lightningkite.kiteui.reactive.AppState

/**
 * A foreground service that keeps the process alive while [backgroundJobs] is above zero, so leaving the app
 * mid-processing doesn't lose the photo.
 *
 * It stops itself when the count returns to zero and, if the app isn't on screen, posts a "Photo ready"
 * notification that opens the newest saved photo.
 */
class ProcessingService : Service() {
    companion object {
        private const val PROCESSING_CHANNEL = "processing"
        private const val READY_CHANNEL = "ready"
        private const val PROCESSING_ID = 1
        private const val READY_ID = 2
        private var watching = false

        /** Starts this service whenever [backgroundJobs] rises above zero; safe to call more than once. */
        fun watchBackgroundJobs(context: Context) {
            if (watching) return
            watching = true
            val app = context.applicationContext
            createChannels(app)
            var last = backgroundJobs.value
            backgroundJobs.addListener {
                val count = backgroundJobs.value
                if (last == 0 && count > 0) start(app)
                last = count
            }
            if (last > 0) start(app)
        }

        private fun start(app: Context) {
            try {
                ContextCompat.startForegroundService(app, Intent(app, ProcessingService::class.java))
            } catch (e: IllegalStateException) {
                // Claude: Android 12+ refuses to start a foreground service while the app is in the background.
                Log.w("ProcessingService", "Couldn't start processing service", e)
            }
        }

        private fun createChannels(app: Context) {
            if (Build.VERSION.SDK_INT < 26) return
            app.getSystemService(NotificationManager::class.java).createNotificationChannels(listOf(
                NotificationChannel(PROCESSING_CHANNEL, "Processing", NotificationManager.IMPORTANCE_LOW),
                NotificationChannel(READY_CHANNEL, "Photo ready", NotificationManager.IMPORTANCE_DEFAULT),
            ))
        }
    }

    private var removeListener: (() -> Unit)? = null

    override fun onCreate() {
        super.onCreate()
        removeListener = backgroundJobs.addListener { update() }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // Claude: startForeground must be called after startForegroundService even if the jobs already finished.
        showProgress(backgroundJobs.value.coerceAtLeast(1))
        update()
        return START_NOT_STICKY
    }

    private fun update() {
        val count = backgroundJobs.value
        if (count > 0) {
            showProgress(count)
            return
        }
        if (!AppState.inForeground.value) thread { showReady() }
        stopSelf()
    }

    private fun showProgress(count: Int) {
        val notification = NotificationCompat.Builder(this, PROCESSING_CHANNEL)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle(if (count == 1) "Processing 1 photo" else "Processing $count photos")
            .setOngoing(true)
            .setSilent(true)
            .build()
        ServiceCompat.startForeground(this, PROCESSING_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
    }

    private fun showReady() {
        // Claude: latestSavedMedia() trails the save via a ContentObserver, so query MediaStore directly.
        val uri = newestSavedMedia() ?: return
        val view = Intent(Intent.ACTION_VIEW, Uri.parse(uri)).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        val notification = NotificationCompat.Builder(this, READY_CHANNEL)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("Photo ready")
            .setContentIntent(PendingIntent.getActivity(this, 0, view, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT))
            .setAutoCancel(true)
            .build()
        // Claude: silently does nothing if POST_NOTIFICATIONS was denied.
        getSystemService(NotificationManager::class.java).notify(READY_ID, notification)
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        // Claude: Android 15 caps dataSync services at 6 hours a day; the system crashes the app if we don't stop.
        stopSelf()
    }

    override fun onDestroy() {
        removeListener?.invoke()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?) = null
}
