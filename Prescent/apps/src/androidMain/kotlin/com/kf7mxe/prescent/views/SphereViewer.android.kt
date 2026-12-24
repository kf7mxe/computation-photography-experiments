package com.kf7mxe.prescent.views

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Rect
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import com.lightningkite.kiteui.views.*
import com.lightningkite.reactive.context.reactive
import com.lightningkite.reactive.core.Reactive
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

actual fun ElementWriter.sphereViewer(path: Reactive<String?>, rightEye: Reactive<String?>) {
    val view = SphereView(AndroidAppContext.applicationCtx)
    // Claude: read the context out here; inside the super-constructor call `this` is NativeElement's companion.
    val kiteContext = (this as ViewWriter).context
    val element = object : NativeElement(kiteContext) {
        override val native: View = view
    }
    write(element) {}
    reactive { view.load(path(), rightEye()) }
}

/** Equirectangular image plus where it sits in the full sphere, read from its GPano XMP. */
private class Panorama(val pixels: IntArray, val width: Int, val height: Int, val fullWidth: Int, val fullHeight: Int, val top: Int)

/** Decodes panoramas one at a time, so switching images quickly doesn't pile up decodes of full-size images. */
private val decoder = Executors.newSingleThreadExecutor()

/**
 * Renders a perspective view of an equirectangular panorama on the CPU at half resolution, a quarter while touched.
 * Dragging turns the view, pinching changes the field of view.
 */
private class SphereView(context: Context) : View(context) {
    private var panorama: Panorama? = null
    /** The file [panorama] was decoded from, which lags [loadedPaths] while a load is under way. */
    private var panoramaPath: String? = null
    private var rightPanorama: Panorama? = null
    @Volatile private var loadedPaths: Pair<String?, String?>? = null
    private var touching = false
    private var yawDeg = 0.0
    private var pitchDeg = 0.0
    private var fovDeg = 80.0
    private var frame: Bitmap? = null
    private var frameBuffer = IntArray(0)
    private val destRect = Rect()
    private var lastX = 0f
    private var lastY = 0f

    private val scaleDetector = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(detector: ScaleGestureDetector): Boolean {
            fovDeg = (fovDeg / detector.scaleFactor).coerceIn(30.0, 110.0)
            invalidate()
            return true
        }
    })

    fun load(path: String?, rightPath: String?) {
        val paths = path to rightPath
        if (paths == loadedPaths) return
        loadedPaths = paths
        if (path == null) { panorama = null; panoramaPath = null; rightPanorama = null; invalidate(); return }
        val reuse = if (path == panoramaPath) panorama else null
        decoder.execute {
            // Claude: a newer load was asked for while this one waited its turn
            if (loadedPaths != paths) return@execute
            val left = reuse ?: decodePanorama(path)
            val right = rightPath?.let { decodePanorama(it) }
            post {
                if (loadedPaths == paths) {
                    // Claude: toggling the anaglyph keeps the view where it was
                    if (path != panoramaPath) { yawDeg = 0.0; pitchDeg = 0.0 }
                    panorama = left
                    panoramaPath = path
                    rightPanorama = right
                    invalidate()
                }
            }
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(event)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                // Claude: keep a surrounding scroll view from stealing horizontal and vertical drags
                parent?.requestDisallowInterceptTouchEvent(true)
                lastX = event.x; lastY = event.y
                touching = true
            }
            MotionEvent.ACTION_MOVE -> if (!scaleDetector.isInProgress && event.pointerCount == 1) {
                val degreesPerPixel = fovDeg / width.coerceAtLeast(1)
                // Content follows the finger, so the view turns the opposite way
                yawDeg -= (event.x - lastX) * degreesPerPixel
                pitchDeg = (pitchDeg + (event.y - lastY) * degreesPerPixel).coerceIn(-89.0, 89.0)
                lastX = event.x; lastY = event.y
                invalidate()
            } else {
                lastX = event.x; lastY = event.y
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                touching = false
                invalidate()
            }
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val pano = panorama ?: return
        // Claude: both eyes come from the same capture, so they share size and crop
        val right = rightPanorama?.takeIf { it.width == pano.width && it.height == pano.height }
        // Claude: every pixel costs two atan2 and a sqrt on the UI thread; a coarser view keeps drags smooth
        val divisor = if (touching) 4 else 2
        val w = (width / divisor).coerceAtLeast(1)
        val h = (height / divisor).coerceAtLeast(1)
        if (frame?.width != w || frame?.height != h) {
            frame?.recycle()
            frame = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            frameBuffer = IntArray(w * h)
        }

        val yaw = yawDeg * PI / 180; val pitch = pitchDeg * PI / 180
        // Camera axes in (east, up, north), matching the stitcher
        val fx = sin(yaw) * cos(pitch); val fy = sin(pitch); val fz = cos(yaw) * cos(pitch)
        val rx = cos(yaw); val rz = -sin(yaw)
        val dx = sin(pitch) * sin(yaw); val dy = -cos(pitch); val dz = sin(pitch) * cos(yaw)
        val pixelsPerTan = (w / 2.0) / tan(fovDeg / 2 * PI / 180)

        val colScale = pano.fullWidth / (2 * PI)
        val rowScale = pano.fullHeight / PI
        for (y in 0 until h) {
            val v = (y - h / 2.0) / pixelsPerTan
            for (x in 0 until w) {
                val u = (x - w / 2.0) / pixelsPerTan
                val vx = fx + u * rx + v * dx
                val vy = fy + v * dy
                val vz = fz + u * rz + v * dz
                val lon = atan2(vx, vz)
                val lat = atan2(vy, sqrt(vx * vx + vz * vz))
                val col = (((lon + PI) * colScale).toInt()).mod(pano.width)
                val row = ((PI / 2 - lat) * rowScale).toInt() - pano.top
                val i = row * pano.width + col
                frameBuffer[y * w + x] = when {
                    row !in 0 until pano.height -> 0xFF000000.toInt()
                    right == null -> pano.pixels[i]
                    // Red from the left eye, green and blue from the right
                    else -> (pano.pixels[i] and 0xFFFF0000.toInt()) or (right.pixels[i] and 0x0000FFFF)
                }
            }
        }
        val bmp = frame!!
        bmp.setPixels(frameBuffer, 0, w, 0, 0, w, h)
        destRect.set(0, 0, width, height)
        canvas.drawBitmap(bmp, null, destRect, null)
    }
}

private fun decodePanorama(path: String): Panorama? {
    val file = File(path)
    if (!file.exists()) return null
    // XMP sits near the start of the file
    val buffer = ByteArray(minOf(file.length(), 128L * 1024).toInt())
    file.inputStream().use { input ->
        var read = 0
        while (read < buffer.size) {
            val n = input.read(buffer, read, buffer.size - read)
            if (n < 0) break
            read += n
        }
    }
    val head = buffer.toString(Charsets.ISO_8859_1)
    fun xmpInt(name: String): Int? =
        Regex("""GPano:$name(?:>|=")(\d+)""").find(head)?.groupValues?.get(1)?.toIntOrNull()

    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(path, bounds)
    var sample = 1
    while (bounds.outWidth / sample > 4096) sample *= 2
    val bitmap = BitmapFactory.decodeFile(path, BitmapFactory.Options().apply { inSampleSize = sample }) ?: return null
    val width = bitmap.width; val height = bitmap.height
    val pixels = IntArray(width * height)
    bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
    bitmap.recycle()

    val croppedWidth = xmpInt("CroppedAreaImageWidthPixels")
    val fullWidth = xmpInt("FullPanoWidthPixels")
    val fullHeight = xmpInt("FullPanoHeightPixels")
    val top = xmpInt("CroppedAreaTopPixels")
    return if (croppedWidth != null && fullWidth != null && fullHeight != null && top != null) {
        val scale = width.toDouble() / croppedWidth
        Panorama(pixels, width, height, (fullWidth * scale).toInt(), (fullHeight * scale).toInt(), (top * scale).toInt())
    } else {
        // No metadata: assume a full-width panorama centred on the horizon
        Panorama(pixels, width, height, width, width / 2, (width / 2 - height) / 2)
    }
}
