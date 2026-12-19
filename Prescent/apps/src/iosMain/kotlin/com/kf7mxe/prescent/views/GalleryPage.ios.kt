package com.kf7mxe.prescent.views

// iOS gallery disk access not yet implemented
actual fun loadBracketSetsFromDisk(): List<GalleryPage.BracketSet> = emptyList()
actual fun deleteBracketSetFromDisk(bracketSet: GalleryPage.BracketSet) = Unit
actual fun loadPhotoSpheresFromDisk(): List<String> = emptyList()
actual fun deletePhotoSphereFromDisk(path: String) = Unit
