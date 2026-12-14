package com.microsoft.graphrag.index

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.EncodingType
import com.knuddels.jtokkit.api.IntArrayList
import java.nio.file.Files
import java.nio.file.Path
import java.util.UUID

/**
 * Splits documents into overlapping chunks and converts them to text units.
 *
 * @property chunkSize Maximum size of each chunk in characters.
 * @property overlap Overlap size between consecutive chunks in characters.
 */
class DocumentChunker(
    private val chunkSize: Int = 1000,
    private val overlap: Int = 200,
    encodingModel: String? = null,
) {
    private val encoding =
        encodingModel?.let { name ->
            Encodings.newLazyEncodingRegistry().getEncoding(name).orElseThrow {
                IllegalArgumentException("Unsupported encoding_model: $name")
            }
        }

    init {
        require(chunkSize > 0 && overlap in 0 until chunkSize) { "Chunk size must be positive and overlap smaller than size." }
    }

    /**
     * Loads all files under the input directory and chunks their content.
     *
     * @param inputDir Directory containing input documents.
     * @return List of document chunks across all files.
     */
    fun loadAndChunk(inputDir: Path): List<DocumentChunk> = loadAndChunk(inputDir) { true }

    internal fun loadAndChunk(
        inputDir: Path,
        include: (Path) -> Boolean,
    ): List<DocumentChunk> = loadAndChunk(inputDir, include) { }

    internal fun loadAndChunk(
        inputDir: Path,
        include: (Path) -> Boolean,
        onDocument: (IndexDocument) -> Unit,
    ): List<DocumentChunk> {
        if (!Files.exists(inputDir)) {
            return emptyList()
        }
        val chunks = mutableListOf<DocumentChunk>()
        Files.walk(inputDir).use { stream ->
            stream.filter { Files.isRegularFile(it) && include(it) }.sorted().forEach { path ->
                val content = Files.readString(path)
                onDocument(IndexDocument(path.toString(), content))
                chunks += chunkText(content, path.toString())
            }
        }
        return chunks
    }

    /**
     * Chunks the provided text into overlapping slices.
     *
     * @param text Text to split into chunks.
     * @param sourcePath Source path recorded for each chunk.
     * @return List of generated document chunks.
     */
    fun chunkText(
        text: String,
        sourcePath: String,
    ): List<DocumentChunk> {
        val normalized = text.replace("\r\n", "\n")
        val tokenizer = encoding
        val tokens = tokenizer?.encodeOrdinary(normalized)
        val length = tokens?.size() ?: normalized.length
        val bytes = if (tokens != null) normalized.toByteArray() else byteArrayOf()
        val offsets = if (tokens == null) IntArray(0) else IntArray(length + 1)
        if (tokens != null) {
            val token = IntArrayList(1)
            for (i in 0 until length) {
                token.clear()
                token.add(tokens[i])
                offsets[i + 1] = offsets[i] + tokenizer.decodeBytes(token).size
            }
        }

        fun partial(index: Int) = tokens != null && index < length && bytes[offsets[index]].toInt() and 0xc0 == 0x80
        return buildList {
            var start = 0
            while (start < length) {
                var end = start + minOf(chunkSize, length - start)
                while (partial(end)) end++
                val slice = if (tokens == null) normalized.substring(start, end) else bytes.decodeToString(offsets[start], offsets[end])
                add(DocumentChunk(id = UUID.randomUUID().toString(), sourcePath = sourcePath, text = slice))
                if (end == length) break
                start = maxOf(start + 1, end - overlap)
                while (partial(start)) start++
            }
        }
    }

    internal fun countTokens(text: String): Int = (encoding ?: defaultTokenizer).countTokensOrdinary(text)

    private companion object {
        val defaultTokenizer by lazy { Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.O200K_BASE) }
    }

    /**
     * Converts document chunks into text units.
     *
     * @param chunks Chunks to convert.
     * @return List of text units derived from chunks.
     */
    fun toTextUnits(chunks: List<DocumentChunk>): List<TextUnit> =
        chunks.map { chunk ->
            TextUnit(
                id = "tu-${chunk.id}",
                chunkId = chunk.id,
                text = chunk.text,
                sourcePath = chunk.sourcePath,
            )
        }
}
