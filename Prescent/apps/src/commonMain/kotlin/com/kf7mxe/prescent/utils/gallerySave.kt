package com.kf7mxe.prescent.utils

import com.kf7mxe.prescent.views.PhotoEdit
import kotlin.concurrent.Volatile

/**
 * One processing page's Save while it runs: the [edit] to apply to photos it saves from one of its [inputs], and
 * the gallery item it saved.
 */
class GallerySave(val inputs: List<String>, val edit: PhotoEdit) {
    /** The `content://` URI of the last photo this save put in the gallery, or `null` before then or where unknown. */
    @Volatile
    var savedUri: String? = null
}

/**
 * Runs [block] with [save] as the save in progress, so every gallery save it makes, on whichever thread its
 * coroutines move to, applies the edit and records its URI there.
 */
expect suspend fun <T> withGallerySave(save: GallerySave, block: suspend () -> T): T
