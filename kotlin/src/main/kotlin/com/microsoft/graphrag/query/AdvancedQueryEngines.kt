package com.microsoft.graphrag.query

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.Encoding
import com.knuddels.jtokkit.api.EncodingType
import com.microsoft.graphrag.index.Claim
import com.microsoft.graphrag.index.CommunityAssignment
import com.microsoft.graphrag.index.CommunityReport
import com.microsoft.graphrag.index.CommunityReportEmbedding
import com.microsoft.graphrag.index.Covariate
import com.microsoft.graphrag.index.Entity
import com.microsoft.graphrag.index.EntitySummary
import com.microsoft.graphrag.index.Relationship
import com.microsoft.graphrag.index.TextEmbedding
import com.microsoft.graphrag.index.TextUnit
import com.microsoft.graphrag.index.VectorSearch
import com.microsoft.graphrag.query.LocalSearchContextBuilder.ConversationHistory
import com.microsoft.graphrag.query.QueryCallbacks
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler
import dev.langchain4j.model.embedding.EmbeddingModel
import dev.langchain4j.model.openai.OpenAiChatModel
import dev.langchain4j.model.openai.OpenAiStreamingChatModel
import dev.langchain4j.model.output.Response
import dev.langchain4j.service.AiServices
import dev.langchain4j.service.SystemMessage
import dev.langchain4j.service.UserMessage
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.future.await
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonPrimitive
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.sqrt
import dev.langchain4j.data.message.SystemMessage as ChatSystemMessage
import dev.langchain4j.data.message.UserMessage as ChatUserMessage

/**
 * Local search mirrors the Python local search by prioritizing entity-centric context (entity summaries if available,
 * otherwise source chunks). It now also blends in relationships, claims, community reports, and optional conversation
 * history, with a similarity fallback for legacy indexes lacking source associations.
 */
@Suppress("LongParameterList")
class LocalQueryEngine(
    private val streamingModel: OpenAiStreamingChatModel,
    private val embeddingModel: EmbeddingModel,
    private val vectorStore: VectorSearch,
    private val textUnits: List<TextUnit>,
    private val textEmbeddings: List<TextEmbedding>,
    private val entities: List<Entity>,
    private val entitySummaries: List<EntitySummary>,
    private val relationships: List<Relationship>,
    private val claims: List<Claim>,
    private val covariates: Map<String, List<Covariate>>,
    private val communities: List<CommunityAssignment>,
    private val communityReports: List<CommunityReport>,
    private val topKEntities: Int = 5,
    private val topKRelationships: Int = 10,
    private val topKClaims: Int = 10,
    private val topKCommunities: Int = 3,
    private val maxContextTokens: Int = 12_000,
    private val columnDelimiter: String = "|",
    private val maxContextChars: Int = 800,
    private val callbacks: List<QueryCallbacks> = emptyList(),
    private val modelParams: ModelParams = ModelParams(),
    private val systemPrompt: String = DEFAULT_LOCAL_SEARCH_SYSTEM_PROMPT,
    private val textUnitProp: Double = 0.5,
    private val communityProp: Double = 0.25,
    private val conversationHistoryMaxTurns: Int = 5,
    private val encoding: Encoding = Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE),
) {
    /**
     * Generates an answer to the given question by building a local context, invoking the model, and
     * aggregating results.
     *
     * Builds context from entities, relationships, claims, communities, and optional conversation history,
     * constructs a prompt
     * (optionally requesting JSON), runs the model to produce an answer, and aggregates context, follow-up
     * queries, a score,
     * and LLM/token usage metrics into a QueryResult.
     *
     * @param question The user's question to answer.
     * @param responseType A descriptor that influences the style or format of the response (injected into the prompt).
     * @param conversationHistory Optional recent conversation turns to include in context; empty list means no history.
     * @param driftQuery Optional overarching DRIFT query.
     * @param driftFollowups Maximum number of follow-up questions requested by the DRIFT template.
     * @return A QueryResult containing the model's answer text, the context chunks and context records used,
     * any follow-up
     * queries, an optional score, and aggregated LLM call and token usage metrics.
     */
    suspend fun answer(
        question: String,
        responseType: String,
        conversationHistory: List<String> = emptyList(),
        driftQuery: String? = null,
        driftFollowups: Int = 0,
    ): QueryResult {
        val contextResult =
            buildLocalContext(question, conversationHistory)
        val prompt = buildPrompt(responseType, contextResult.contextText, driftQuery, driftFollowups)
        callbacks.forEach { it.onContext(contextResult.contextRecords) }
        val parsed = generate(prompt, question)
        val promptTokens = encoding.countTokens(prompt)
        val answerText = if (modelParams.jsonResponse) parsed.raw else parsed.response
        val answerTokens = encoding.countTokens(answerText)
        val llmCallsCategories = mapOf("response" to 1, "build_context" to contextResult.llmCalls)
        val promptTokensCategories = mapOf("response" to promptTokens, "build_context" to contextResult.promptTokens)
        val outputTokensCategories = mapOf("response" to answerTokens, "build_context" to contextResult.outputTokens)
        return QueryResult(
            answer = answerText,
            context = contextResult.contextChunks,
            contextRecords = contextResult.contextRecords.toImmutableContextRecords(),
            contextText = contextResult.contextText,
            followUpQueries = parsed.followUps,
            score = parsed.score,
            llmCalls = contextResult.llmCalls + 1,
            promptTokens = contextResult.promptTokens + promptTokens,
            outputTokens = contextResult.outputTokens + answerTokens,
            llmCallsCategories = llmCallsCategories,
            promptTokensCategories = promptTokensCategories,
            outputTokensCategories = outputTokensCategories,
        )
    }

    /**
     * Produces context chunks relevant to the supplied question and optional conversation history.
     *
     * @param question The user's query to find contextual chunks for.
     * @param conversationHistory Optional prior messages in chronological order to provide conversational
     * context; pass an empty list for no history.
     * @return A list of QueryContextChunk containing the selected and ranked context pieces for the query.
     */
    suspend fun buildContext(
        question: String,
        conversationHistory: List<String> = emptyList(),
    ): List<QueryContextChunk> = buildLocalContext(question, conversationHistory).contextChunks

    private suspend fun buildLocalContext(
        question: String,
        conversationHistory: List<String>,
    ) = contextBuilder.buildContext(
        query = question,
        conversationHistory = toConversationHistory(conversationHistory),
        conversationHistoryMaxTurns = conversationHistoryMaxTurns,
        maxContextTokens = maxContextTokens,
        topKMappedEntities = topKEntities,
        topKRelationships = topKRelationships,
        topKClaims = topKClaims,
        topKCommunities = topKCommunities,
        textUnitProp = textUnitProp,
        communityProp = communityProp,
        includeEntityRank = true,
        includeRelationshipWeight = true,
    )

    private fun buildPrompt(
        responseType: String,
        context: String,
        driftQuery: String?,
        driftFollowups: Int,
    ): String =
        systemPrompt
            .renderQueryPrompt(
                "context_data" to context,
                "response_type" to responseType,
                "global_query" to driftQuery.orEmpty(),
                "followups" to driftFollowups,
            ).let { rendered ->
                buildString {
                    append(rendered)
                    if (!driftQuery.isNullOrBlank() && "{global_query}" !in systemPrompt) append("\nOverall question: $driftQuery")
                    if (modelParams.jsonResponse) append("\nReturn a JSON object.")
                }
            }

    /**
     * Streams a completion for the given prompt, aggregates the emitted tokens, and parses the final response
     * into a ParsedAnswer.
     *
     * Streams tokens from the configured streaming model, forwarding each partial token to registered
     * callbacks. If the model produces a full response it is parsed as structured JSON (if possible) into a
     * ParsedAnswer; on generation failure the raw text "No response generated." is parsed and returned.
     *
     * @param prompt The full prompt to send to the streaming model.
     * @return A ParsedAnswer representing the final parsed response (including any follow-up queries or score
     * if present).
     */
    private suspend fun generate(
        systemPrompt: String,
        userMessage: String,
    ): ParsedAnswer {
        val builder = StringBuilder()
        val future = CompletableFuture<String>()
        streamingModel.chat(
            listOf(
                ChatSystemMessage(systemPrompt),
                ChatUserMessage(userMessage),
            ),
            object : StreamingChatResponseHandler {
                override fun onPartialResponse(partialResponse: String) {
                    builder.append(partialResponse)
                    callbacks.forEach { it.onLLMNewToken(partialResponse) }
                }

                override fun onCompleteResponse(response: ChatResponse) {
                    future.complete(builder.toString().ifEmpty { response.aiMessage().text().orEmpty() })
                }

                override fun onError(error: Throwable) {
                    future.completeExceptionally(error)
                }
            },
        )
        val raw = future.await()
        return parseStructuredAnswer(raw)
    }

    /**
     * Streams model-generated tokens for a question using a locally built context and notifies callbacks as
     * tokens arrive.
     *
     * Builds a context from local data and optional conversation history, constructs the final prompt
     * (optionally enforcing a JSON-only response), and emits partial response tokens from the streaming model
     * as they are produced.
     *
     * @param question The user's question to answer.
     * @param responseType The desired response type or format hint inserted into the prompt.
     * @param conversationHistory Past user messages in chronological order; empty by default.
     * @param driftQuery Optional global/drift query to include or replace context-related placeholders in the prompt.
     * @return A Flow that emits partial response tokens (`String`) as the streaming model produces them; the
     * flow completes when the model finishes or fails with an error.
     */
    fun streamAnswer(
        question: String,
        responseType: String,
        conversationHistory: List<String> = emptyList(),
        driftQuery: String? = null,
        driftFollowups: Int = 0,
    ): Flow<String> =
        callbackFlow {
            val contextResult =
                buildLocalContext(question, conversationHistory)
            val prompt = buildPrompt(responseType, contextResult.contextText, driftQuery, driftFollowups)
            callbacks.forEach { it.onContext(contextResult.contextRecords) }
            val builder = StringBuilder()
            streamingModel.chat(
                listOf(
                    ChatSystemMessage(prompt),
                    ChatUserMessage(question),
                ),
                object : StreamingChatResponseHandler {
                    override fun onPartialResponse(partialResponse: String) {
                        builder.append(partialResponse)
                        callbacks.forEach { it.onLLMNewToken(partialResponse) }
                        trySend(partialResponse)
                    }

                    override fun onCompleteResponse(response: ChatResponse) {
                        if (builder.isEmpty()) {
                            response
                                .aiMessage()
                                .text()
                                ?.takeIf(String::isNotEmpty)
                                ?.let { trySend(it) }
                        }
                        close()
                    }

                    override fun onError(error: Throwable) {
                        close(error)
                    }
                },
            )
            awaitClose {}
        }.buffer(Channel.UNLIMITED)

    /**
     * Parses a raw model response string into a ParsedAnswer containing an answer, follow-up queries, and an
     * optional score.
     *
     * If `raw` is a JSON object with a `response` string, an optional `follow_up_queries` array of strings, and
     * an optional numeric `score`,
     * those values are extracted and returned. If parsing fails or the JSON is not an object, returns a
     * fallback ParsedAnswer with
     * the original `raw` as the answer, an empty follow-up list, and a null score.
     *
     * @return A ParsedAnswer with `answer`, `followUps`, and `score` populated from the input when available,
     * or a fallback containing the raw text otherwise.
     */
    private fun parseStructuredAnswer(raw: String): ParsedAnswer {
        val fallback = ParsedAnswer(raw = raw, response = raw, followUps = emptyList(), score = null)
        return runCatching {
            val element = Json.parseToJsonElement(unwrapJsonResponse(raw))
            val obj = element as? JsonObject ?: return fallback
            val response = obj["response"]?.jsonPrimitive?.content ?: raw
            val followUps =
                (obj["follow_up_queries"] as? JsonArray)
                    ?.mapNotNull { it.jsonPrimitive.contentOrNull }
                    .orEmpty()
            val score = obj["score"]?.jsonPrimitive?.doubleOrNull
            ParsedAnswer(raw = raw, response = response, followUps = followUps, score = score)
        }.getOrElse { fallback }
    }

    private data class ParsedAnswer(
        val raw: String,
        val response: String,
        val followUps: List<String>,
        val score: Double?,
    )

    private val contextBuilder =
        LocalSearchContextBuilder(
            embeddingModel = embeddingModel,
            vectorStore = vectorStore,
            textUnits = textUnits,
            textEmbeddings = textEmbeddings,
            entities = entities,
            entitySummaries = entitySummaries,
            relationships = relationships,
            claims = claims,
            covariates = covariates,
            communities = communities,
            communityReports = communityReports,
            columnDelimiter = columnDelimiter,
        )

    /**
     * Create a ConversationHistory from a list of user messages.
     *
     * @param history The list of user messages in chronological order.
     * @return A `ConversationHistory` with each message wrapped as a user `ConversationTurn`, or `null` if
     * `history` is empty.
     */
    private fun toConversationHistory(history: List<String>): LocalSearchContextBuilder.ConversationHistory? =
        if (history.isEmpty()) {
            null
        } else {
            LocalSearchContextBuilder.ConversationHistory(
                history.map { LocalSearchContextBuilder.ConversationTurn(LocalSearchContextBuilder.ConversationTurn.Role.USER, it) },
            )
        }
}

/**
 * Global search leans on community reports; it embeds the summaries and selects
 * the most relevant communities as context.
 */
class GlobalQueryEngine(
    private val chatModel: OpenAiChatModel,
    private val embeddingModel: EmbeddingModel,
    private val communityReports: List<CommunityReport>,
    private val communityReportEmbeddings: List<CommunityReportEmbedding> = emptyList(),
    private val topK: Int = 3,
    private val maxContextChars: Int = 1000,
) {
    private val logger = KotlinLogging.logger {}
    private val communityEmbeddingCache =
        ConcurrentHashMap<Int, List<Double>>().apply {
            communityReportEmbeddings.forEach { put(it.communityId, it.vector) }
        }

    /**
     * Produce an answer for the given question formatted according to the specified response type.
     *
     * @param question The user's question to be answered.
     * @param responseType A descriptor that controls the format or style of the response (for example, a
     * directive like `"short_answer"` or `"json"`).
     * @return A `QueryResult` containing the generated answer and the context chunks that were used to produce it.
     */
    suspend fun answer(
        question: String,
        responseType: String,
    ): QueryResult {
        val context = buildContext(question)
        val prompt = buildPrompt(responseType, context)
        val answer = generate(prompt)
        return QueryResult(answer = answer, context = context)
    }

    /**
     * Builds a ranked list of community-level context chunks relevant to the provided question.
     *
     * Embeds the question, compares it to cached or newly computed embeddings of each community report
     * using cosine similarity, caches any newly computed report embeddings, excludes reports whose
     * embeddings could not be obtained, and returns the top-k results sorted by descending score.
     *
     * @param question The user query to use when scoring community report relevance.
     * @return A list of `QueryContextChunk` objects (id, text, score) representing the most relevant
     * communities, sorted by descending relevance score.
     */
    suspend fun buildContext(question: String): List<QueryContextChunk> {
        val queryEmbedding = embed(question) ?: return emptyList()
        val scored =
            communityReports
                .mapNotNull { report ->
                    val summaryEmbedding =
                        communityEmbeddingCache[report.communityId]
                            ?: embed(report.summary)?.also { communityEmbeddingCache[report.communityId] = it }
                            ?: return@mapNotNull null
                    val score = cosineSimilarity(queryEmbedding, summaryEmbedding)
                    QueryContextChunk(id = report.communityId.toString(), text = report.summary, score = score)
                }.sortedByDescending { it.score }
                .take(topK)
        return scored
    }

    /**
     * Builds the system prompt by injecting the provided report context and response type into the
     * reduce-system template.
     *
     * @param responseType A short descriptor of the desired response style or intent that will replace
     * `{response_type}` in the template.
     * @param context A list of QueryContextChunk whose `id` and `text` are formatted as `report_id|summary`
     * rows and inserted into the `{report_data}` placeholder.
     * @return The completed system prompt string with the report context block, the specified response type,
     * and the `{max_length}` placeholder set to 500.
     */
    private fun buildPrompt(
        responseType: String,
        context: List<QueryContextChunk>,
    ): String {
        val header = "report_id|summary"
        val rows =
            context.joinToString("\n") { chunk ->
                "${chunk.id}|${chunk.text.take(maxContextChars)}"
            }
        val contextBlock = "$header\n$rows"
        return REDUCE_SYSTEM_PROMPT
            .renderQueryPrompt("report_data" to contextBlock, "response_type" to responseType, "max_length" to 500)
    }

    /**
     * Compute an embedding vector for the given text.
     *
     * @param text The input text to embed.
     * @return The embedding as a list of `Double`, or `null` if embedding could not be obtained.
     */
    private suspend fun embed(text: String): List<Double>? =
        withContext(Dispatchers.IO) {
            runCatching {
                val response: Response<dev.langchain4j.data.embedding.Embedding> = embeddingModel.embed(text)
                response
                    .content()
                    .vector()
                    .asList()
                    .map { it.toDouble() }
            }.getOrElse { error ->
                logger.warn { "Embedding failed for global search ($error)" }
                null
            }
        }

    /**
     * Obtains a model-generated response for the given prompt.
     *
     * If the responder fails or returns null, returns the literal string "No response generated.".
     *
     * @return The responder's text reply, or `"No response generated."` when no reply is available.
     */
    private suspend fun generate(prompt: String): String =
        withContext(Dispatchers.IO) {
            runCatching { responder.answer(prompt) }.getOrNull() ?: "No response generated."
        }

    /**
     * Computes the cosine similarity between two numeric vectors.
     *
     * @param a First vector (embedding) to compare.
     * @param b Second vector (embedding) to compare.
     * @return The cosine similarity in the range [-1.0, 1.0] when both vectors are non-empty, equal-length, and
     * have non-zero magnitude; returns `0.0` if either vector is empty, lengths differ, or either magnitude is
     * zero.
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

    private val responder: ContextResponder =
        AiServices.create(ContextResponder::class.java, chatModel)
}

/**
 * DRIFT search is a hybrid: it gathers global (community) context and combines
 * it with local entity/text snippets before asking the model to respond.
 */
class DriftQueryEngine(
    private val chatModel: OpenAiChatModel,
    private val globalEngine: GlobalQueryEngine,
    private val localEngine: LocalQueryEngine,
    private val maxCombinedContext: Int = 8,
) {
    /**
     * Answers a question by combining global and local contexts, building a prompt, and generating a response.
     *
     * @param question The user question to answer.
     * @param responseType The desired response style or format inserted into the prompt.
     * @return A [QueryResult] containing the generated answer and the combined, deduplicated, scored context
     * chunks used to produce it.
     */
    suspend fun answer(
        question: String,
        responseType: String,
    ): QueryResult {
        val globalContext = globalEngine.buildContext(question)
        val localContext = localEngine.buildContext(question)
        val combined =
            (globalContext + localContext)
                .distinctBy { it.id }
                .sortedByDescending { it.score }
                .take(maxCombinedContext)

        val prompt = buildPrompt(question, responseType, combined)
        val answer = generate(prompt)
        return QueryResult(answer = answer, context = combined)
    }

    /**
     * Builds the system prompt for the drift/local hybrid engine by inserting the question,
     * the response type instruction, and a formatted context block into the DRIFT_LOCAL_SYSTEM_PROMPT.
     *
     * The context block is formatted as a table with header `source_id|text` and one row per
     * `QueryContextChunk` in `context`; each row contains the chunk id and up to 800 characters
     * of the chunk text.
     *
     * @param question The user's query to include in the prompt.
     * @param responseType An instruction or label describing the desired response style or format.
     * @param context The list of context chunks to include as source rows in the prompt.
     * @return The final system prompt string with the question, response type, and formatted context embedded.
     */
    private fun buildPrompt(
        question: String,
        responseType: String,
        context: List<QueryContextChunk>,
    ): String {
        val header = "source_id|text"
        val rows =
            context.joinToString("\n") { chunk ->
                "${chunk.id}|${chunk.text.take(800)}"
            }
        val contextBlock = "$header\n$rows"
        return DRIFT_LOCAL_SYSTEM_PROMPT
            .renderQueryPrompt(
                "context_data" to contextBlock,
                "response_type" to responseType,
                "global_query" to question,
                "followups" to 5,
            )
    }

    /**
     * Obtains a model-generated response for the given prompt.
     *
     * If the responder fails or returns null, returns the literal string "No response generated.".
     *
     * @return The responder's text reply, or `"No response generated."` when no reply is available.
     */
    private suspend fun generate(prompt: String): String =
        withContext(Dispatchers.IO) {
            runCatching { responder.answer(prompt) }.getOrNull() ?: "No response generated."
        }

    private val responder: ContextResponder =
        AiServices.create(ContextResponder::class.java, chatModel)
}

private interface ContextResponder {
    /**
     * Produces an answer to the provided user prompt using only the context contained in that prompt.
     *
     * @param prompt The user message containing the question and any context the assistant should use.
     * @return The assistant's answer as a plain string.
     */
    @SystemMessage("You are a helpful assistant. Answer the question using only the provided context.")
    fun answer(
        @UserMessage prompt: String,
    ): String
}

internal val DEFAULT_LOCAL_SEARCH_SYSTEM_PROMPT =
    loadQueryPrompt("local_search_system_prompt")

private val REDUCE_SYSTEM_PROMPT = GlobalSearchEngine.DEFAULT_REDUCE_SYSTEM_PROMPT

internal val DRIFT_LOCAL_SYSTEM_PROMPT = loadQueryPrompt("drift_search_system_prompt")
