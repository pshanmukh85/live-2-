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
import io.ktor.client.request.header
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsText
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
    val safetySettings: List<GeminiSafetySetting> = listOf(
        GeminiSafetySetting("HARM_CATEGORY_HARASSMENT", "BLOCK_NONE"),
        GeminiSafetySetting("HARM_CATEGORY_HATE_SPEECH", "BLOCK_NONE"),
        GeminiSafetySetting("HARM_CATEGORY_SEXUALLY_EXPLICIT", "BLOCK_NONE"),
        GeminiSafetySetting("HARM_CATEGORY_DANGEROUS_CONTENT", "BLOCK_NONE")
    ),
    val generationConfig: GeminiGenerationConfig = GeminiGenerationConfig()
)

@Serializable
private data class GeminiSafetySetting(
    val category: String,
    val threshold: String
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
    val content: GeminiContent? = null,
    val finishReason: String? = null
)

@Serializable
private data class GeminiDetectedBlock(
    val original: String = "",
    val translated: String = "",
    @SerialName("box_2d") val box2d: List<Double> = emptyList()
)

class GeminiVisionOcrTranslator {

    private val jsonParser = Json {
        ignoreUnknownKeys = true
        isLenient = true
        encodeDefaults = true
        explicitNulls = false
    }

    private val httpClient = HttpClient(OkHttp) {
        install(ContentNegotiation) {
            json(jsonParser)
        }
        install(HttpTimeout) {
            requestTimeoutMillis = 25_000L
            connectTimeoutMillis = 8_000L
            socketTimeoutMillis = 25_000L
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
          "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
        ) {
            header("x-goog-api-key", apiKey.trim())
            contentType(ContentType.Application.Json)
            setBody(request)
        }

        if (!response.status.isSuccess()) {
            val errBody = runCatching { response.bodyAsText() }.getOrDefault("")
            val hint = when (response.status.value) {
                400 -> "Bad key/request"
                403 -> "Key forbidden"
                404 -> "Model not found"
                429 -> "Rate limit/quota"
                else -> errBody.take(40)
            }
            throw IllegalStateException("HTTP ${response.status.value} ($hint)")
        }

        val parsed = response.body<GeminiResponse>()
        val candidate = parsed.candidates.firstOrNull()
        val rawText = candidate?.content?.parts?.firstOrNull()?.text?.trim()
            ?: throw IllegalStateException("Empty response (${candidate?.finishReason ?: "no candidates"})")

        val jsonArrayText = extractJsonArray(rawText)
        val detected = jsonParser.decodeFromString<List<GeminiDetectedBlock>>(jsonArrayText)
        val width = bitmap.width
        val height = bitmap.height

        detected.mapNotNull { item ->
            if (item.translated.isBlank() || item.box2d.size != 4) return@mapNotNull null
            val ymin = item.box2d[0].coerceIn(0.0, 1000.0)
            val xmin = item.box2d[1].coerceIn(0.0, 1000.0)
            val ymax = item.box2d[2].coerceIn(0.0, 1000.0)
            val xmax = item.box2d[3].coerceIn(0.0, 1000.0)

            val bounds = TextBounds(
                left = (xmin / 1000.0 * width).roundToInt(),
                top = (ymin / 1000.0 * height).roundToInt(),
                right = (xmax / 1000.0 * width).roundToInt(),
                bottom = (ymax / 1000.0 * height).roundToInt()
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

    private fun extractJsonArray(raw: String): String {
        val cleaned = raw
            .removePrefix("```json")
            .removePrefix("```")
            .removeSuffix("```")
            .trim()
        val start = cleaned.indexOf('[')
        val end = cleaned.lastIndexOf(']')
        return if (start != -1 && end > start) cleaned.substring(start, end + 1) else cleaned
    }

    private fun encodeBitmapToBase64Jpeg(bitmap: Bitmap): String {
        val maxDim = 960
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
            target.compress(Bitmap.CompressFormat.JPEG, 80, out)
        } finally {
            if (target !== bitmap) target.recycle()
        }
        return Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
    }

    fun close() {
        httpClient.close()
    }
}
