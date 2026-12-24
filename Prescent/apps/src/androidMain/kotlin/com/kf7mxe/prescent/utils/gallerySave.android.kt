package com.kf7mxe.prescent.utils

import kotlinx.coroutines.asContextElement
import kotlinx.coroutines.withContext

private val currentSave = ThreadLocal<GallerySave?>()

/** Returns the save in progress on this thread (see [withGallerySave]), or `null` outside one. */
internal fun currentGallerySave(): GallerySave? = currentSave.get()

actual suspend fun <T> withGallerySave(save: GallerySave, block: suspend () -> T): T =
    withContext(currentSave.asContextElement(save)) { block() }
