package com.kf7mxe.prescent.utils

import android.Manifest
import android.os.Build
import com.lightningkite.kiteui.views.AndroidAppContext

actual suspend fun requestNotificationPermission(): Boolean =
    Build.VERSION.SDK_INT < 33 || AndroidAppContext.requestPermissions(Manifest.permission.POST_NOTIFICATIONS).accepted

actual suspend fun requestGalleryWritePermission() {
    if (Build.VERSION.SDK_INT < 29) AndroidAppContext.requestPermissions(Manifest.permission.WRITE_EXTERNAL_STORAGE)
}

actual suspend fun requestGalleryReadPermission(): Boolean {
    val permissions = if (Build.VERSION.SDK_INT >= 33) arrayOf(Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.READ_MEDIA_VIDEO)
        else arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
    return AndroidAppContext.requestPermissions(*permissions).accepted
}
