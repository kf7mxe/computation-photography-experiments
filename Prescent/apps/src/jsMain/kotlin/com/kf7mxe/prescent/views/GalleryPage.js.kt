package com.kf7mxe.prescent.views

// Gallery/disk access not available in the browser build
actual fun loadBracketSetsFromDisk(): List<GalleryPage.BracketSet> = emptyList()
actual fun deleteBracketSetFromDisk(bracketSet: GalleryPage.BracketSet) = Unit
actual fun loadPhotoSpheresFromDisk(): List<String> = emptyList()
actual fun deletePhotoSphereFromDisk(path: String) = Unit

actual fun loadSavedMedia(): List<SavedMedia> = emptyList()
actual fun latestSavedMedia(): com.lightningkite.reactive.core.Signal<String?> = noSavedMedia
private val noSavedMedia = com.lightningkite.reactive.core.Signal<String?>(null)
actual fun openInPhotoViewer(uri: String) = Unit
actual fun shareMedia(uri: String) = Unit
actual fun shareMediaList(uris: List<String>) = Unit
actual fun deleteSavedMedia(uris: List<String>, onDone: () -> Unit) = Unit
actual fun editMedia(uri: String) = Unit
