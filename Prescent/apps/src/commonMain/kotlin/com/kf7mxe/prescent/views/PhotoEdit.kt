package com.kf7mxe.prescent.views

/**
 * A turn, straightening and center crop applied to a photo when it's saved.
 *
 * The photo is first turned by [rotation90] quarter turns clockwise and by [straightenDegrees], then cut down to
 * the largest rectangle of its own shape that has no empty corners. That rectangle is narrowed to [aspect]
 * (long side over short side, following the photo's orientation; `null` keeps its shape) and finally shrunk
 * around its center by [zoom].
 */
data class PhotoEdit(
    val rotation90: Int = 0,
    val straightenDegrees: Float = 0f,
    val aspect: Float? = null,
    val zoom: Float = 1f,
)

/**
 * Returns the path of a small copy of the image at [path] with [edit] applied, or `null` when this platform
 * can't render it.
 */
expect suspend fun editedPreview(path: String, edit: PhotoEdit): String?
