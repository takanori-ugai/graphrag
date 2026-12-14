package com.microsoft.graphrag.query

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.Encoding
import com.knuddels.jtokkit.api.EncodingType
import com.microsoft.graphrag.index.TextEmbedding
import com.microsoft.graphrag.index.TextUnit
import com.microsoft.graphrag.index.VectorSearch
import dev.langchain4j.model.embedding.EmbeddingModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.sqrt

/**
 * Basic search context builder that mirrors the Python BasicSearchContext: embeds the query, retrieves similar
 * text units, enforces a token budget, and returns both the rendered context text and structured records.
 */
@Suppress("LongParameterList")
class BasicSearchContextBuilder(
    private val embeddingModel: EmbeddingModel,
    private val vectorStore: VectorSearch,
    private val textUnits: List<TextUnit>,
    private val textEmbeddings: List<TextEmbedding>,
    private val columnDelimiter: String = "|",
    private val encoding: Encoding = Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE),
    private val textIdColumn: String = "id",
    private val textColumn: String = "text",
) {
    /**
     * Result of building a basic search context.
     *
     * @property contextText Rendered context string.
     * @property contextChunks Selected context chunks with scores.
     * @property contextRecords Structured context records keyed by name.
     * @property llmCalls LLM call count attributed to context building.
     * @property promptTokens Prompt token count for context building.
     * @property outputTokens Output token count for context building.
     * @property llmCallsCategories LLM call counts grouped by category.
     * @property promptTokensCategories Prompt token counts grouped by category.
     * @property outputTokensCategories Output token counts grouped by category.
     */
    data class BasicContextResult(
        val contextText: String,
        val contextChunks: List<QueryContextChunk>,
        val contextRecords: Map<String, List<MutableMap<String, String>>>,
        val llmCalls: Int = 0,
        val promptTokens: Int = 0,
        val outputTokens: Int = 0,
        val llmCallsCategories: Map<String, Int> = emptyMap(),
        val promptTokensCategories: Map<String, Int> = emptyMap(),
        val outputTokensCategories: Map<String, Int> = emptyMap(),
    )

    /**
     * Builds a token-budgeted search context by retrieving and ranking text chunks relevant to `query`.
     *
     * The method embeds the query (unless `query` is empty), attempts nearest-chunk retrieval from the vector store,
     * and falls back to embedding-based scoring of precomputed text embeddings when needed. It assembles a header
     * and delimited rows (columns are `textIdColumn` and `textColumn`) until `maxContextTokens` would be exceeded.
     *
     * @param query The user query text; when empty, embedding-based nearest retrieval is skipped.
     * @param k Maximum number of candidate chunks to consider for ranking (default 10).
     * @param maxContextTokens Maximum allowed tokens for the returned context (including the header).
     * @param contextName Map key under which the selected context records are returned.
     * @return A [BasicContextResult] containing:
     *   - `contextText`: rendered header and selected rows (delimited by `columnDelimiter`),
     *   - `contextChunks`: selected `QueryContextChunk` entries,
     *   - `contextRecords`: a map from `contextName` to the list of record maps,
     *   - token and LLM usage metrics keyed by the "build_context" category.
     */
    @Suppress("CyclomaticComplexMethod", "LongMethod")
    suspend fun buildContext(
        query: String,
        k: Int = 10,
        maxContextTokens: Int = 12_000,
        contextName: String = "sources",
    ): BasicContextResult {
        val queryEmbedding = if (query.isEmpty()) null else embed(query)
        val textByChunkId = textUnits.associateBy { it.id } + textUnits.associateBy { it.chunkId }
        val citationIds = textUnits.associate { it.id to (it.shortId ?: it.id) }
        val nearest =
            if (queryEmbedding.isNullOrEmpty()) {
                emptyList()
            } else {
                withContext(Dispatchers.IO) { vectorStore.nearestTextChunks(queryEmbedding, k) }
                    .mapNotNull { (chunkId, distance) ->
                        textByChunkId[chunkId]?.let { QueryContextChunk(it.id, it.text, distance) }
                    }
            }

        val fallback =
            if (nearest.isNotEmpty() || queryEmbedding.isNullOrEmpty()) {
                emptyList()
            } else {
                require(textEmbeddings.none { it.vector.isNotEmpty() } || textEmbeddings.any { it.vector.size == queryEmbedding.size }) {
                    "Query embedding dimension does not match the text embeddings."
                }
                textEmbeddings
                    .mapNotNull { embedding ->
                        if (embedding.vector.size != queryEmbedding.size || embedding.vector.any { !it.isFinite() }) return@mapNotNull null
                        val unit = textByChunkId[embedding.chunkId] ?: return@mapNotNull null
                        val score = cosineSimilarity(queryEmbedding, embedding.vector)
                        QueryContextChunk(unit.id, unit.text, score)
                    }.sortedByDescending { it.score }
                    .take(k)
            }

        val matches = (nearest.ifEmpty { fallback }).associateBy { it.id }
        val ranked = textUnits.mapNotNull { matches[it.id] }.distinctBy { it.id }
        val header = "$textIdColumn$columnDelimiter$textColumn"
        val rows = StringBuilder()
        val contextChunks = mutableListOf<QueryContextChunk>()
        val contextRecords = mutableListOf<MutableMap<String, String>>()
        var tokens = tokenCount("$header\n")

        for (chunk in ranked) {
            val citationId = citationIds.getValue(chunk.id)
            val row =
                listOf(
                    citationId,
                    chunk.text,
                ).joinToString(columnDelimiter) { escapeContextCell(it.replace("\\", "\\\\"), columnDelimiter) } +
                    "\n"
            val rowTokens = tokenCount(row)
            if (tokens + rowTokens > maxContextTokens) {
                break
            }
            rows.append(row)
            tokens += rowTokens
            contextChunks += chunk
            contextRecords +=
                mutableMapOf(
                    textIdColumn to citationId,
                    textColumn to chunk.text,
                    (if (textIdColumn == "source_id") "persistent_id" else "source_id") to chunk.id,
                )
        }

        val contextText = if (query.isNotEmpty() && ranked.isEmpty()) "\n" else "$header\n$rows"

        return BasicContextResult(
            contextText = contextText,
            contextChunks = contextChunks,
            contextRecords = mapOf(contextName to contextRecords),
            llmCalls = 0,
            promptTokens = tokenCount(contextText),
            outputTokens = 0,
            llmCallsCategories = mapOf("build_context" to 0),
            promptTokensCategories = mapOf("build_context" to tokenCount(contextText)),
            outputTokensCategories = mapOf("build_context" to 0),
        )
    }

    /**
     * Compute an embedding vector for the given text using the configured embedding model.
     *
     * @param text The input text to embed.
     * @return The embedding vector as a list of `Double`.
     */
    private suspend fun embed(text: String): List<Double> =
        withContext(Dispatchers.IO) {
            try {
                embeddingModel.embedQuery(text).map(Float::toDouble)
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (_: Exception) {
                emptyList()
            }
        }

    /**
     * Count tokens in the given text using the configured encoding.
     *
     * @return The number of tokens in the provided text.
     */
    private fun tokenCount(text: String): Int = encoding.countTokensOrdinary(text)

    /**
     * Compute the cosine similarity between two vectors.
     *
     * @param a The first vector.
     * @param b The second vector (must be the same length as `a`).
     * @return Similarity in the range -1.0 to 1.0; 0.0 if either vector is empty, lengths differ, or either
     * vector has zero magnitude.
     */
    private fun cosineSimilarity(
        a: List<Double>,
        b: List<Double>,
    ): Double {
        if (a.isEmpty() || b.isEmpty() || a.size != b.size) return 0.0
        var dot = 0.0
        var magA = 0.0
        var magB = 0.0
        for (i in a.indices) {
            dot += a[i] * b[i]
            magA += a[i] * a[i]
            magB += b[i] * b[i]
        }
        val denom = sqrt(magA) * sqrt(magB)
        return if (denom == 0.0) 0.0 else dot / denom
    }
}
