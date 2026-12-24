package com.kf7mxe.prescent.utils

actual suspend fun requestNotificationPermission(): Boolean = true
actual suspend fun requestGalleryWritePermission() = Unit
actual suspend fun requestGalleryReadPermission(): Boolean = true
