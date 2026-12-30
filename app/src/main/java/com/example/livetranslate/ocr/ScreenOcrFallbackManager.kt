package com.example.livetranslate.ocr

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.DisplayMetrics
import android.view.WindowManager
import com.example.livetranslate.core.ExtractedNode
import com.example.livetranslate.core.TextBounds
import com.example.livetranslate.core.TranslatedBlock
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.chinese.ChineseTextRecognizerOptions
import com.google.mlkit.vision.text.devanagari.DevanagariTextRecognizerOptions
import com.google.mlkit.vision.text.japanese.JapaneseTextRecognizerOptions
import com.google.mlkit.vision.text.korean.KoreanTextRecognizerOptions
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class ScreenOcrFallbackManager(
    private val context: Context,
    private val setOverlayVisible: suspend (Boolean) -> Unit,
    private val onStatusUpdate: (String?) -> Unit,
    private val onNodesExtracted: suspend (List<ExtractedNode>, Bitmap) -> Unit,
    private val onDirectTranslatedBlocks: suspend (List<TranslatedBlock>, Bitmap) -> Unit,
    private val onSessionStopped: () -> Unit
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val geminiVision = GeminiVisionOcrTranslator()

    private val latinRecognizer by lazy { TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS) }
    private val koreanRecognizer by lazy { TextRecognition.getClient(KoreanTextRecognizerOptions.Builder().build()) }
    private val japaneseRecognizer by lazy { TextRecognition.getClient(JapaneseTextRecognizerOptions.Builder().build()) }
    private val chineseRecognizer by lazy { TextRecognition.getClient(ChineseTextRecognizerOptions.Builder().build()) }
    private val devanagariRecognizer by lazy { TextRecognition.getClient(DevanagariTextRecognizerOptions.Builder().build()) }

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureThread: HandlerThread? = null

    private val isScanning = AtomicBoolean(false)
    @Volatile private var pendingFrameDeferred: CompletableDeferred<Bitmap?>? = null
    @Volatile private var latestBitmap: Bitmap? = null
    private val bitmapLock = Any()

    private var captureWidth = 0
    private var captureHeight = 0

    companion object {
        private const val LARGE_TEXT_SCALE = 0.38f
        private const val DEDUP_IOU_THRESHOLD = 0.30f
    }

    private fun recognizerFor(sourceLang: String): TextRecognizer = when (sourceLang) {
        TranslateLanguage.KOREAN -> koreanRecognizer
        TranslateLanguage.JAPANESE -> japaneseRecognizer
        TranslateLanguage.CHINESE -> chineseRecognizer
        TranslateLanguage.HINDI -> devanagariRecognizer
        else -> latinRecognizer
    }

    fun start(resultCode: Int, data: Intent) {
        stop()

        val projectionManager =
            context.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val projection = projectionManager.getMediaProjection(resultCode, data) ?: return
        mediaProjection = projection

        val windowManager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = windowManager.currentWindowMetrics.bounds
            captureWidth = bounds.width()
            captureHeight = bounds.height()
        } else {
            val metrics = DisplayMetrics()
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.getRealMetrics(metrics)
            captureWidth = metrics.widthPixels
            captureHeight = metrics.heightPixels
        }
        val densityDpi = context.resources.displayMetrics.densityDpi

        captureThread = HandlerThread("ScreenOcrCapture").apply { start() }
        val handler = Handler(captureThread!!.looper)

        projection.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                stop()
                onSessionStopped()
            }
        }, handler)

        imageReader = ImageReader.newInstance(captureWidth, captureHeight, PixelFormat.RGBA_8888, 2).apply {
            setOnImageAvailableListener({ reader ->
                val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                val bmp = try {
                    imageToBitmap(image, captureWidth, captureHeight)
                } catch (_: Exception) {
                    null
                } finally {
                    image.close()
                }
                if (bmp != null) {
                    synchronized(bitmapLock) {
                        latestBitmap?.recycle()
                        latestBitmap = bmp
                    }
                    pendingFrameDeferred?.let { deferred ->
                        if (!deferred.isCompleted) {
                            pendingFrameDeferred = null
                            deferred.complete(bmp.copy(Bitmap.Config.ARGB_8888, false))
                        }
                    }
                }
            }, handler)
        }

        virtualDisplay = projection.createVirtualDisplay(
            "LiveTranslateOcrDisplay",
            captureWidth,
            captureHeight,
            densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface,
            null,
            handler
        )
    }

    fun triggerCleanScan(
        sourceLang: String,
        targetLang: String,
        useComicSfxMode: Boolean = false,
        geminiApiKey: String = ""
    ) {
        if (mediaProjection == null) {
            onStatusUpdate("OCR not started — tap OCR")
            return
        }
        if (!isScanning.compareAndSet(false, true)) return

        scope.launch {
            onStatusUpdate(
                if (useComicSfxMode && geminiApiKey.isNotBlank()) "Scanning SFX (Gemini)..."
                else "Scanning ${sourceLang.uppercase()}..."
            )
            var cleanBitmap: Bitmap? = null
            try {
                val frameRequest = CompletableDeferred<Bitmap?>()
                pendingFrameDeferred = frameRequest

                setOverlayVisible(false)
                delay(80L)

                cleanBitmap = withTimeoutOrNull(250L) { frameRequest.await() }
                    ?: synchronized(bitmapLock) {
                        latestBitmap?.takeIf { !it.isRecycled }?.copy(Bitmap.Config.ARGB_8888, false)
                    }
                pendingFrameDeferred = null
            } finally {
                setOverlayVisible(true)
            }

            try {
                val bitmap = cleanBitmap
                if (bitmap == null) {
                    onStatusUpdate("No frame captured — scroll slightly & tap Scan")
                    return@launch
                }

                // Comic / SFX Mode via Gemini 2.5 Flash Vision
                if (useComicSfxMode) {
                    if (geminiApiKey.isBlank()) {
                        onStatusUpdate("Add Gemini API key in Settings — using ML Kit")
                    } else {
                        val geminiResult = runCatching {
                            geminiVision.scanAndTranslate(bitmap, sourceLang, targetLang, geminiApiKey)
                        }
                        if (geminiResult.isSuccess) {
                            val blocks = geminiResult.getOrDefault(emptyList())
                            if (blocks.isNotEmpty()) {
                                onDirectTranslatedBlocks(blocks, bitmap)
                                return@launch
                            }
                        } else {
                            val err = geminiResult.exceptionOrNull()?.message?.take(45) ?: "unknown"
                            onStatusUpdate("Gemini: $err (using ML Kit)")
                        }
                    }
                }

                // Default / Fallback: Multi-Scale On-Device ML Kit OCR
                val recognizer = recognizerFor(sourceLang)
                val fullResNodes = runOcrPass(recognizer, bitmap, scale = 1.0f)

                val scaledWidth = (bitmap.width * LARGE_TEXT_SCALE).roundToInt().coerceAtLeast(64)
                val scaledHeight = (bitmap.height * LARGE_TEXT_SCALE).roundToInt().coerceAtLeast(64)
                val scaledBitmap = Bitmap.createScaledBitmap(bitmap, scaledWidth, scaledHeight, true)
                val largeTextNodes = try {
                    runOcrPass(recognizer, scaledBitmap, scale = LARGE_TEXT_SCALE)
                } finally {
                    if (scaledBitmap !== bitmap) scaledBitmap.recycle()
                }

                val mergedNodes = deduplicateNodes(fullResNodes, largeTextNodes)

                if (mergedNodes.isEmpty()) {
                    onStatusUpdate("No ${sourceLang.uppercase()} text found")
                } else {
                    onStatusUpdate("Translating ${mergedNodes.size} lines...")
                    onNodesExtracted(mergedNodes, bitmap)
                }
            } catch (e: Exception) {
                onStatusUpdate("OCR error: ${e.localizedMessage ?: "unknown"}")
            } finally {
                cleanBitmap?.recycle()
                isScanning.set(false)
            }
        }
    }

    private suspend fun runOcrPass(
        recognizer: TextRecognizer,
        bitmap: Bitmap,
        scale: Float
    ): List<ExtractedNode> {
        val inputImage = InputImage.fromBitmap(bitmap, 0)
        val visionText = recognizer.process(inputImage).await()
        val invScale = 1f / scale

        return visionText.textBlocks.flatMap { block ->
            block.lines.mapNotNull { line ->
                val box = line.boundingBox ?: return@mapNotNull null
                val text = line.text.trim()
                if (text.isEmpty()) return@mapNotNull null

                val mappedBounds = TextBounds(
                    left = (box.left * invScale).roundToInt(),
                    top = (box.top * invScale).roundToInt(),
                    right = (box.right * invScale).roundToInt(),
                    bottom = (box.bottom * invScale).roundToInt()
                )
                ExtractedNode(
                    id = "${mappedBounds.left}_${mappedBounds.top}_${text.hashCode()}",
                    originalText = text,
                    bounds = mappedBounds
                )
            }
        }
    }

    private fun deduplicateNodes(
        primary: List<ExtractedNode>,
        secondary: List<ExtractedNode>
    ): List<ExtractedNode> {
        val combined = primary.toMutableList()
        for (candidate in secondary) {
            val overlapsExisting = combined.any { existing ->
                computeIoU(existing.bounds, candidate.bounds) >= DEDUP_IOU_THRESHOLD
            }
            if (!overlapsExisting) {
                combined.add(candidate)
            }
        }
        return combined
    }

    private fun computeIoU(a: TextBounds, b: TextBounds): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)

        if (interRight <= interLeft || interBottom <= interTop) return 0f

        val interArea = (interRight - interLeft).toLong() * (interBottom - interTop).toLong()
        val areaA = a.width.coerceAtLeast(0).toLong() * a.height.coerceAtLeast(0).toLong()
        val areaB = b.width.coerceAtLeast(0).toLong() * b.height.coerceAtLeast(0).toLong()
        val unionArea = areaA + areaB - interArea
        return if (unionArea > 0L) interArea.toFloat() / unionArea.toFloat() else 0f
    }

    private fun imageToBitmap(image: Image, width: Int, height: Int): Bitmap {
        val plane = image.planes[0]
        val buffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val rowPadding = rowStride - pixelStride * width

        val paddedBitmap = Bitmap.createBitmap(
            width + rowPadding / pixelStride,
            height,
            Bitmap.Config.ARGB_8888
        )
        paddedBitmap.copyPixelsFromBuffer(buffer)

        return if (rowPadding == 0) {
            paddedBitmap
        } else {
            val cropped = Bitmap.createBitmap(paddedBitmap, 0, 0, width, height)
            paddedBitmap.recycle()
            cropped
        }
    }

    fun stop() {
        pendingFrameDeferred?.cancel()
        pendingFrameDeferred = null
        synchronized(bitmapLock) {
            latestBitmap?.recycle()
            latestBitmap = null
        }
        virtualDisplay?.release()
        virtualDisplay = null
        imageReader?.close()
        imageReader = null
        mediaProjection?.stop()
        mediaProjection = null
        captureThread?.quitSafely()
        captureThread = null
    }

    fun destroy() {
        stop()
        geminiVision.close()
        runCatching { latinRecognizer.close() }
        runCatching { koreanRecognizer.close() }
        runCatching { japaneseRecognizer.close() }
        runCatching { chineseRecognizer.close() }
        runCatching { devanagariRecognizer.close() }
        scope.cancel()
    }
}
