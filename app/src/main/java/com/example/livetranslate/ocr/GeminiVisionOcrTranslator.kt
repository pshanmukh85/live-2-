package com.example.livetranslate.ocr

import android.graphics.Bitmap
import android.util.Base64
import com.example.livetranslate.core.TextBounds
import com.example.livetranslate.core.TranslatedBlock
import io.ktor.client.HttpClient
import io.ktor.client.call.body
import io.ktor.client.engine.okhttp.OkHttp
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.request.parameter
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.http.ContentType
import io.ktor.http.contentType
import io.ktor.http.isSuccess
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.ByteArrayOutputStream
import kotlin.math.roundToInt

@Serializable
private data class GeminiRequest(
    val contents: List<GeminiContent>,
    val generationConfig: GeminiGenerationConfig = GeminiGenerationConfig()
)

@Serializable
private data class GeminiContent(
    val parts: List<GeminiPart>
)

@Serializable
private data class GeminiPart(
    val text: String? = null,
    @SerialName("inline_data") val inlineData: GeminiInlineData? = null
)

@Serializable
private data class GeminiInlineData(
    @SerialName("mime_type") val mimeType: String,
    val data: String
)

@Serializable
private data class GeminiGenerationConfig(
    val temperature: Float = 0.1f,
    @SerialName("responseMimeType") val responseMimeType: String = "application/json"
)

@Serializable
private data class GeminiResponse(
    val candidates: List<GeminiCandidate> = emptyList()
)

@Serializable
private data class GeminiCandidate(
    val content: GeminiContent? = null
)

@Serializable
private data class GeminiDetectedBlock(
    val original: String = "",
    val translated: String = "",
    @SerialName("box_2d") val box2d: List<Int> = emptyList()
)

/**
 * Comic/SFX Vision OCR + Translation powered by Gemini 2.5 Flash.
 * Catches stylized brush-stroke Korean/Japanese/Chinese SFX (e.g., "꽈드득...", "화르르르", "쏴아아")
 * and returns normalized [ymin, xmin, ymax, xmax] bounding boxes in a single pass.
 */
class GeminiVisionOcrTranslator {

    private val jsonParser = Json {
        ignoreUnknownKeys = true
        isLenient = true
    }

    private val httpClient = HttpClient(OkHttp) {
        install(ContentNegotiation) {
            json(jsonParser)
        }
        install(HttpTimeout) {
            requestTimeoutMillis = 15_000L
            connectTimeoutMillis = 5_000L
            socketTimeoutMillis = 15_000L
        }
    }

    suspend fun scanAndTranslate(
        bitmap: Bitmap,
        sourceLang: String,
        targetLang: String,
        apiKey: String
    ): List<TranslatedBlock> = withContext(Dispatchers.IO) {
        val base64Jpeg = encodeBitmapToBase64Jpeg(bitmap)

        val prompt = """
            You are a comic/webtoon/manhwa OCR and translation engine.
            Detect ALL visible text in this screenshot written in language "$sourceLang", including:
            - Speech bubbles and narration boxes
            - Stylized, tilted, vertical, or hand-drawn brush sound effects (SFX / onomatopoeia like 꽈드득, 화르르르, 쏴아아)
            - Chapter titles and UI labels
            Ignore the Android status bar at the very top (clock, battery, signal icons) and pure numbers.
            Translate each text region naturally into "$targetLang" (translate SFX into crisp English comic SFX like "CRUNCH...", "WHOOSH", "FWOOSH").
            Return ONLY a JSON array of objects with exact schema:
            [{"original": "text", "translated": "translation", "box_2d": [ymin, xmin, ymax, xmax]}]
            where box_2d coordinates are integers normalized to 0..1000 relative to the image dimensions.
        """.trimIndent()

        val request = GeminiRequest(
            contents = listOf(
                GeminiContent(
                    parts = listOf(
                        GeminiPart(text = prompt),
                        GeminiPart(inlineData = GeminiInlineData("image/jpeg", base64Jpeg))
                    )
                )
            )
        )

        val response = httpClient.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        ) {
            parameter("key", apiKey)
            contentType(ContentType.Application.Json)
            setBody(request)
        }

        if (!response.status.isSuccess()) {
            throw IllegalStateException("Gemini HTTP ${response.status.value}")
        }

        val rawText = response.body<GeminiResponse>()
            .candidates.firstOrNull()
            ?.content?.parts?.firstOrNull()?.text
            ?.trim()
            ?.removePrefix("```json")
            ?.removePrefix("```")
            ?.removeSuffix("```")
            ?.trim()
            ?: return@withContext emptyList()

        val detected = jsonParser.decodeFromString<List<GeminiDetectedBlock>>(rawText)
        val width = bitmap.width
        val height = bitmap.height

        detected.mapNotNull { item ->
            if (item.translated.isBlank() || item.box2d.size != 4) return@mapNotNull null
            val ymin = item.box2d[0].coerceIn(0, 1000)
            val xmin = item.box2d[1].coerceIn(0, 1000)
            val ymax = item.box2d[2].coerceIn(0, 1000)
            val xmax = item.box2d[3].coerceIn(0, 1000)

            val bounds = TextBounds(
                left = (xmin / 1000f * width).roundToInt(),
                top = (ymin / 1000f * height).roundToInt(),
                right = (xmax / 1000f * width).roundToInt(),
                bottom = (ymax / 1000f * height).roundToInt()
            )
            if (bounds.isEmpty || bounds.width < 12 || bounds.height < 12) return@mapNotNull null

            TranslatedBlock(
                id = "gem_${bounds.left}_${bounds.top}_${item.translated.hashCode()}",
                originalText = item.original,
                translatedText = item.translated,
                bounds = bounds
            )
        }
    }

    private fun encodeBitmapToBase64Jpeg(bitmap: Bitmap): String {
        val maxDim = 1080
        val scale = if (bitmap.width > maxDim || bitmap.height > maxDim) {
            maxDim.toFloat() / maxOf(bitmap.width, bitmap.height).toFloat()
        } else {
            1f
        }
        val target = if (scale < 1f) {
            Bitmap.createScaledBitmap(
                bitmap,
                (bitmap.width * scale).roundToInt().coerceAtLeast(1),
                (bitmap.height * scale).roundToInt().coerceAtLeast(1),
                true
            )
        } else {
            bitmap
        }

        val out = ByteArrayOutputStream()
        try {
            target.compress(Bitmap.CompressFormat.JPEG, 82, out)
        } finally {
            if (target !== bitmap) target.recycle()
        }
        return Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
    }

    fun close() {
        httpClient.close()
    }
}
