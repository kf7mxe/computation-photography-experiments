package com.kf7mxe.prescent.views

import android.net.Uri
import com.lightningkite.kiteui.FileReference
import com.lightningkite.kiteui.models.ImageLocal
import com.lightningkite.kiteui.models.ImageSource
import java.io.File

// Claude: ImageRemote goes through Glide's HTTP-only GlideUrl, so file:// paths fail there.
actual fun localImage(path: String): ImageSource =
    ImageLocal(FileReference(if (path.startsWith("/")) Uri.fromFile(File(path)) else Uri.parse(path)))
