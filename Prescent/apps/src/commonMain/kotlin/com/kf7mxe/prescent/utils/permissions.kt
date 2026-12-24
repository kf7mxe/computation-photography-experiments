package com.kf7mxe.prescent.utils

import com.kf7mxe.prescent.notificationsAskedStore
import com.lightningkite.reactive.core.AppScope
import kotlinx.coroutines.launch

/** Asks for permission to post notifications and returns whether the app may; `true` where none is needed. */
expect suspend fun requestNotificationPermission(): Boolean

/** Asks for permission to save into the shared Pictures folder, where the platform needs one (Android 9 and older). */
expect suspend fun requestGalleryWritePermission()

/**
 * Asks to see every photo and video in the device gallery, not only the ones this install saved, and returns
 * whether the app may.
 */
expect suspend fun requestGalleryReadPermission(): Boolean

/** Asks for [requestNotificationPermission] the first time this is called after installing, and never again. */
fun askForNotificationsOnce() {
    if (notificationsAskedStore.value) return
    notificationsAskedStore.value = true
    AppScope.launch { requestNotificationPermission() }
}
