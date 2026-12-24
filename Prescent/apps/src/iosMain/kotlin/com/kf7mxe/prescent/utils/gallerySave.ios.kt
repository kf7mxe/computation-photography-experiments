package com.kf7mxe.prescent.utils

actual suspend fun <T> withGallerySave(save: GallerySave, block: suspend () -> T): T = block()
