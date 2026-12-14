package com.microsoft.graphrag.query

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.Encoding
import com.knuddels.jtokkit.api.EncodingType
import com.microsoft.graphrag.index.CommunityReport
import com.microsoft.graphrag.query.LocalSearchContextBuilder.ConversationHistory
import com.microsoft.graphrag.query.LocalSearchContextBuilder.ConversationTurn
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.chat.response.PartialResponse
import dev.langchain4j.model.chat.response.PartialResponseContext
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler
import dev.langchain4j.model.chat.response.StreamingHandle
import dev.langchain4j.model.openai.OpenAiStreamingChatModel
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.future.await
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.apache.commons.math3.random.MersenneTwister
import java.util.Collections.swap
import java.util.concurrent.CompletableFuture
import kotlin.math.abs
import kotlin.math.min

/**
 * Result of a global map-reduce search.
 *
 * @property answer Final aggregated answer.
 * @property mapResponses Map-phase responses for each context chunk.
 * @property reduceContextText Combined context text used in reduction.
 * @property contextRecords Structured context records for map/reduce stages.
 * @property llmCalls Total LLM calls across stages.
 * @property promptTokens Total prompt tokens across stages.
 * @property outputTokens Total output tokens across stages.
 * @property llmCallsCategories LLM call counts grouped by stage.
 * @property promptTokensCategories Prompt token counts grouped by stage.
 * @property outputTokensCategories Output token counts grouped by stage.
 */
data class GlobalSearchResult(
    val answer: String,
    val mapResponses: List<QueryResult>,
    val reduceContextText: String,
    val contextRecords: Map<String, List<Map<String, String>>>,
    val llmCalls: Int,
    val promptTokens: Int,
    val outputTokens: Int,
    val llmCallsCategories: Map<String, Int>,
    val promptTokensCategories: Map<String, Int>,
    val outputTokensCategories: Map<String, Int>,
)

private data class ContextBuildResult(
    val chunks: List<String>,
    val contextRecords: Map<String, List<MutableMap<String, String>>>,
    val llmCalls: Int,
    val promptTokens: Int,
    val outputTokens: Int,
)

private data class SelectionResult(
    val reports: List<CommunityReport>,
    val contextRecords: Map<String, List<MutableMap<String, String>>>,
    val llmCalls: Int,
    val promptTokens: Int,
    val outputTokens: Int,
)

private data class RatingResult(
    val communityId: Int,
    val rating: Int,
    val promptTokens: Int,
    val outputTokens: Int,
)

/**
 * Global search engine that mirrors Python's map-reduce flow over community reports.
 */
@Suppress("LongParameterList", "TooManyFunctions")
class GlobalSearchEngine(
    private val streamingModel: OpenAiStreamingChatModel,
    private val communityReports: List<CommunityReport>,
    private val communityHierarchy: Map<Int, Int> = emptyMap(),
    private val communityLevel: Int? = null,
    private val dynamicCommunitySelection: Boolean = false,
    private val dynamicThreshold: Int = 1,
    private val dynamicKeepParent: Boolean = false,
    private val dynamicNumRepeats: Int = 1,
    private val dynamicUseSummary: Boolean = false,
    private val dynamicMaxLevel: Int = 2,
    private val callbacks: List<QueryCallbacks> = emptyList(),
    private val mapSystemPrompt: String = DEFAULT_MAP_SYSTEM_PROMPT,
    private val reduceSystemPrompt: String = DEFAULT_REDUCE_SYSTEM_PROMPT,
    private val responseType: String = "Multiple Paragraphs",
    private val allowGeneralKnowledge: Boolean = false,
    private val generalKnowledgeInstruction: String = DEFAULT_GENERAL_KNOWLEDGE_INSTRUCTION,
    private val ratingPrompt: String = DEFAULT_COMMUNITY_RATING_PROMPT,
    private val mapMaxLength: Int = 1_000,
    private val reduceMaxLength: Int = 2_000,
    private val maxContextTokens: Int = 8_000,
    private val maxDataTokens: Int = maxContextTokens,
    private val encoding: Encoding = Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE),
    concurrentRequests: Int = 32,
    private val communityWeights: Map<Int, Int> = emptyMap(),
    private val shuffleReports: Boolean = true,
    private val reportShuffleSeed: Int = 86,
    private val conversationHistoryMaxTurns: Int = 5,
    private val mapModel: OpenAiStreamingChatModel = streamingModel,
    private val reduceModel: OpenAiStreamingChatModel = streamingModel,
) {
    private val requestSlots = Semaphore(concurrentRequests)

    /**
     * Performs a map-reduce search over the configured community reports and returns the aggregated result.
     *
     * @param question The user query to search for.
     * @param conversationHistory Ordered list of previous conversation turns, earliest first, to include as context.
     * @return A [GlobalSearchResult] containing the final answer, the list of per-chunk map responses, the
     * reduced context text, context records, total LLM call and token counts, and per-phase category breakdowns
     * for build, map, and reduce.
     */
    suspend fun search(
        question: String,
        conversationHistory: List<String> = emptyList(),
    ): GlobalSearchResult =
        coroutineScope {
            val contextResult = buildContextChunks(question, conversationHistory)
            callbacks.forEach { it.onContext(contextResult.contextRecords) }
            callbacks.forEach { it.onMapResponseStart(contextResult.chunks) }

            val mapResponses =
                contextResult.chunks
                    .map { chunk -> async { requestSlots.withPermit { mapStep(question, chunk) } } }
                    .awaitAll()
            callbacks.forEach { it.onMapResponseEnd(mapResponses) }

            val reduceResult = reduceStep(question, mapResponses)

            val llmCallsCategories =
                mapOf(
                    "build_context" to contextResult.llmCalls,
                    "map" to mapResponses.sumOf { it.llmCalls },
                    "reduce" to reduceResult.llmCalls,
                )
            val promptTokensCategories =
                mapOf(
                    "build_context" to contextResult.promptTokens,
                    "map" to mapResponses.sumOf { it.promptTokens },
                    "reduce" to reduceResult.promptTokens,
                )
            val outputTokensCategories =
                mapOf(
                    "build_context" to contextResult.outputTokens,
                    "map" to mapResponses.sumOf { it.outputTokens },
                    "reduce" to reduceResult.outputTokens,
                )

            GlobalSearchResult(
                answer = reduceResult.answer,
                mapResponses = mapResponses,
                reduceContextText = reduceResult.contextText,
                contextRecords = contextResult.contextRecords.toImmutableContextRecords(),
                llmCalls = llmCallsCategories.values.sum(),
                promptTokens = promptTokensCategories.values.sum(),
                outputTokens = outputTokensCategories.values.sum(),
                llmCallsCategories = llmCallsCategories,
                promptTokensCategories = promptTokensCategories,
                outputTokensCategories = outputTokensCategories,
            )
        }

    /**
     * Builds textual context chunks and associated metadata for the given question and conversation history.
     *
     * Uses report selection to produce one or more context text chunks (conversation section followed by a
     * table of report rows)
     * that each respect the configured maximum context token budget, and assembles context records and LLM
     * token/usage totals
     * for the context-building phase.
     *
     * @param question The user's query driving report selection and context construction.
     * @param conversationHistory Ordered list of prior conversation turns to include in the context.
     * @return A ContextBuildResult containing the list of context text chunks, a map of context records
     * (reports and conversation),
     * and aggregated LLM usage counts (llmCalls, promptTokens, outputTokens) attributable to the
     * context-building step.
     */
    @Suppress("LongMethod", "CyclomaticComplexMethod")
    private suspend fun buildContextChunks(
        question: String,
        conversationHistory: List<String>,
    ): ContextBuildResult {
        val selection = selectReports(question)
        val (conversationSection, conversationRecords) =
            buildConversationHistorySection(
                ConversationHistory(conversationHistory.map { ConversationTurn(ConversationTurn.Role.USER, it) }),
                includeUserOnly = true,
                maxQaTurns = conversationHistoryMaxTurns,
                recencyBias = false,
                tokenBudget = maxContextTokens,
                columnDelimiter = "|",
                tokenCount = ::tokenCount,
            )
        val attributes =
            selection.reports
                .firstOrNull()
                ?.attributes
                .orEmpty()
                .keys - setOf("id", "title", "content", "rank", "occurrence weight")
        val fields = listOf("id", "title") + attributes + listOf("occurrence weight", "content", "rank")
        val header = "${fields.joinToString("|")}\n"
        val ratings = selection.contextRecords["reports"].orEmpty().associateBy { it["id"].orEmpty() }
        val chunks = mutableListOf<String>()
        val contextRecords = linkedMapOf<String, List<MutableMap<String, String>>>()
        val records = mutableListOf<MutableMap<String, String>>()
        val maxWeight = selection.reports.maxOfOrNull { communityWeights[it.communityId] ?: 0 }?.coerceAtLeast(1) ?: 1
        val hasStoredWeight =
            selection.reports
                .firstOrNull()
                ?.attributes
                ?.containsKey("occurrence weight") == true
        val candidates = selection.reports.filter { it.rank?.let { rank -> rank.isFinite() && rank >= 0.0 } == true }
        val reports = if (shuffleReports) shuffleLikePython(candidates) else candidates
        val historyPrefix = if (conversationSection.isBlank()) "" else "$conversationSection\n\n"
        val batch = mutableListOf<ReportRow>()

        // Reserve history first. A report must fit beside it, including the separator.
        fun orderedRows(rows: List<ReportRow>) = rows.sortedWith(compareByDescending<ReportRow> { it.weight }.thenByDescending { it.rank })

        fun render(rows: List<ReportRow>) = historyPrefix + header + orderedRows(rows).joinToString("") { it.text }

        fun commit() {
            if (batch.isEmpty()) return
            val ordered = orderedRows(batch)
            chunks += render(batch)
            records += ordered.map { it.record }
            batch.clear()
        }

        for (report in reports) {
            val id = report.shortId ?: report.communityId.toString()
            val content = report.fullContent?.takeIf(String::isNotBlank) ?: report.summary
            val rank = report.rank ?: 0.0
            val weight =
                if (hasStoredWeight) {
                    report.attributes["occurrence weight"]?.toDoubleOrNull()?.takeIf(Double::isFinite) ?: 0.0
                } else {
                    (communityWeights[report.communityId] ?: 0).toDouble() / maxWeight
                }

            fun reportCells(body: String) =
                listOf(id, report.title ?: report.communityId.toString()) +
                    attributes.map { report.attributes[it].orEmpty() } + listOf(weight.toString(), body, rank.toString())

            fun rowText(cells: List<String>) = cells.joinToString("|") { escapeContextCell(it) } + "\n"
            val cells =
                listOf(content, report.summary).distinct().map(::reportCells).firstOrNull {
                    tokenCount(historyPrefix + header + rowText(it)) <= maxContextTokens
                } ?: continue
            val row = rowText(cells)
            val record =
                fields.zip(cells).toMap().toMutableMap().apply {
                    this["community_id"] = report.communityId.toString()
                    this["in_context"] = "true"
                    ratings[report.communityId.toString()]?.get("rating")?.let { this["rating"] = it }
                }
            val item = ReportRow(row, record, weight, rank)
            if (tokenCount(render(batch + item)) > maxContextTokens) commit()
            batch += item
        }
        commit()
        val used = records.mapTo(hashSetOf()) { it["community_id"] }
        records += ratings.filterKeys { it !in used }.values.map { it.toMutableMap().apply { put("in_context", "false") } }
        if (records.isNotEmpty()) contextRecords["reports"] = records
        if (conversationRecords.isNotEmpty()) contextRecords["conversation history"] = conversationRecords
        val chunkTokens = chunks.sumOf { tokenCount(it) }
        return ContextBuildResult(
            chunks = chunks,
            contextRecords = contextRecords,
            llmCalls = selection.llmCalls,
            promptTokens = selection.promptTokens + chunkTokens,
            outputTokens = selection.outputTokens,
        )
    }

    /**
     * Selects which community reports should be included in the search context.
     *
     * When dynamicCommunitySelection is disabled, returns the filtered reports sorted by rank.
     * When enabled, iteratively rates communities starting from the top level up to dynamicMaxLevel,
     * includes communities whose rating meets or exceeds dynamicThreshold, and optionally promotes
     * or removes parents according to dynamicKeepParent. Accumulates per-report rating metadata and
     * LLM usage metrics incurred during the selection process.
     *
     * @param question The user question used to evaluate report relevance.
     * @return A SelectionResult containing the selected reports (sorted by rank), a map of rating context records
     *         (under the "reports" key when present), and aggregated LLM usage metrics: llmCalls, promptTokens,
     *         and outputTokens.
     */
    @Suppress("LongMethod", "CyclomaticComplexMethod", "NestedBlockDepth", "ReturnCount")
    private suspend fun selectReports(question: String): SelectionResult {
        val filtered =
            if (communityLevel != null) {
                communityReports.filter {
                    val level = levelOf(it.communityId)
                    if (dynamicCommunitySelection) level <= communityLevel else level == communityLevel
                }
            } else {
                communityReports
            }
        if (!dynamicCommunitySelection) {
            return SelectionResult(filtered, emptyMap(), 0, 0, 0)
        }

        val reportsById = filtered.associateBy { it.communityId }
        if (reportsById.isEmpty()) return SelectionResult(emptyList(), emptyMap(), 0, 0, 0)
        val maxLevel = communityLevel?.let { min(it, dynamicMaxLevel) } ?: dynamicMaxLevel
        val levels = reportsById.values.groupBy { levelOf(it.communityId) }
        var queue = levels[0]?.map { it.communityId } ?: emptyList()
        var level = 0
        val ratings = mutableMapOf<Int, Int>()
        var llmCalls = 0
        var promptTokens = 0
        var outputTokens = 0
        val selected = mutableSetOf<Int>()
        val children = mutableMapOf<Int, MutableList<Int>>()
        communityHierarchy.forEach { (child, parent) ->
            children.getOrPut(parent) { mutableListOf() }.add(child)
        }

        while (queue.isNotEmpty() && level <= maxLevel) {
            val results =
                coroutineScope {
                    queue
                        .map { id ->
                            val report = reportsById[id]
                            async {
                                report?.let { requestSlots.withPermit { rateCommunity(question, it) } }
                            }
                        }.awaitAll()
                }.filterNotNull()

            val next = mutableListOf<Int>()
            for (result in results) {
                ratings[result.communityId] = result.rating
                llmCalls += dynamicNumRepeats.coerceAtLeast(1)
                promptTokens += result.promptTokens
                outputTokens += result.outputTokens
                if (result.rating >= dynamicThreshold) {
                    selected += result.communityId
                    children[result.communityId]?.filter { reportsById.containsKey(it) }?.let { next.addAll(it) }
                    if (!dynamicKeepParent) {
                        communityHierarchy[result.communityId]?.let { parent -> selected.remove(parent) }
                    }
                }
            }
            queue = next
            level += 1
            if (queue.isEmpty() && selected.isEmpty() && level <= maxLevel) {
                queue = levels[level]?.map { it.communityId } ?: emptyList()
            }
        }

        val selectedReports = selected.mapNotNull(reportsById::get)
        val ratingRecords =
            if (ratings.isNotEmpty()) {
                mapOf(
                    "reports" to
                        ratings.map { (id, rating) ->
                            mutableMapOf(
                                "id" to id.toString(),
                                "rating" to rating.toString(),
                                "in_context" to if (id in selected) "true" else "false",
                            )
                        },
                )
            } else {
                emptyMap()
            }

        return SelectionResult(
            reports = selectedReports,
            contextRecords = ratingRecords,
            llmCalls = llmCalls,
            promptTokens = promptTokens,
            outputTokens = outputTokens,
        )
    }

    /**
     * Computes the hierarchical depth of a community within the configured communityHierarchy.
     *
     * Traverses parent links from the given communityId up to the root (a missing or negative parent)
     * and returns the number of steps from the community to that root.
     *
     * @param communityId The identifier of the community whose level to compute.
     * @return The number of ancestor links between the community and the root (root communities return 0).
     */
    @Suppress("LoopWithTooManyJumpStatements")
    private fun levelOf(communityId: Int): Int {
        var current: Int? = communityId
        var level = 0
        val seen = mutableSetOf<Int>()
        while (current != null) {
            if (!seen.add(current)) break
            val parent = communityHierarchy[current]
            if (parent == null || parent < 0) break
            level += 1
            current = parent
        }
        return level
    }

    /**
     * Produces a numeric rating for a community report relative to the provided question and returns that
     * rating with token usage metrics.
     *
     * Sends the configured rating prompt (possibly repeated) for the report and aggregates the most frequent
     * numeric rating across repeats.
     *
     * @param question The user question used to contextualize the rating.
     * @param report The CommunityReport being rated.
     * @return A RatingResult containing the report's communityId, the chosen rating (mode of collected ratings,
     * defaulting to 1 if unavailable), and the accumulated prompt and output token counts.
     */
    private suspend fun rateCommunity(
        question: String,
        report: CommunityReport,
    ): RatingResult {
        val description =
            if (dynamicUseSummary || report.fullContent.isNullOrBlank()) {
                report.summary
            } else {
                report.fullContent
            }
        val prompt =
            ratingPrompt
                .renderQueryPrompt("description" to description, "question" to question)
        var promptTokens = 0
        var outputTokens = 0
        val ratings = mutableListOf<Int>()
        repeat(dynamicNumRepeats.coerceAtLeast(1)) {
            promptTokens += tokenCount(prompt)
            val answer = streamAnswer(prompt, question)
            outputTokens += tokenCount(answer)
            val rating =
                runCatching {
                    val element = Json.parseToJsonElement(unwrapJsonResponse(answer))
                    (element as? JsonObject)
                        ?.get("rating")
                        ?.jsonPrimitive
                        ?.content
                        ?.toIntOrNull()
                }.getOrNull() ?: 0
            ratings += rating
        }
        val rating =
            ratings
                .groupingBy { it }
                .eachCount()
                .maxByOrNull { it.value }
                ?.key ?: 0
        return RatingResult(
            communityId = report.communityId,
            rating = rating,
            promptTokens = promptTokens,
            outputTokens = outputTokens,
        )
    }

    /**
     * Generates a per-chunk "map" response for the given question using the provided context.
     *
     * @return `QueryResult` containing the map-phase answer, minimal context records, and LLM/token usage
     * tallied under the "map" category.
     */
    private suspend fun mapStep(
        question: String,
        context: String,
    ): QueryResult {
        val prompt = mapSystemPrompt.renderQueryPrompt("context_data" to context, "max_length" to mapMaxLength)
        val promptTokens = tokenCount(prompt)
        val answerText = streamAnswer(prompt, question, mapModel)
        val outputTokens = tokenCount(answerText)
        return QueryResult(
            answer = answerText,
            context = emptyList(),
            contextRecords = mapOf("reports" to listOf(mapOf("in_context" to "true"))),
            llmCalls = 1,
            promptTokens = promptTokens,
            outputTokens = outputTokens,
            llmCallsCategories = mapOf("map" to 1),
            promptTokensCategories = mapOf("map" to promptTokens),
            outputTokensCategories = mapOf("map" to outputTokens),
        )
    }

    /**
     * Synthesizes a final answer from per-chunk map responses and optional conversation history.
     *
     * Builds a reduce prompt from key points extracted from `mapResponses` (keeps points with score > 0 unless
     * general knowledge is allowed), streams a final reduce answer
     * while accounting tokens and LLM call counts. If no usable points remain and general knowledge is
     * disallowed, returns a sentinel `NO_DATA_ANSWER` with zero usage metrics.
     *
     * @param question The user question to answer.
     * @param mapResponses The list of map-phase `QueryResult`s whose extracted points will be considered for reduction.
     * @return A `QueryResult` containing the synthesized answer, the composed reduce context text, and
     * token/LLM usage categorized for the reduce phase (or a `NO_DATA_ANSWER` result with zero usage when no
     * data is usable).
     */
    @Suppress("LongMethod", "CyclomaticComplexMethod")
    private suspend fun reduceStep(
        question: String,
        mapResponses: List<QueryResult>,
    ): QueryResult {
        val input = buildReductionInput(mapResponses)
        if (input == null) {
            callbacks.forEach { it.onReduceResponseStart("") }
            callbacks.forEach { it.onReduceResponseEnd(NO_DATA_ANSWER) }
            return QueryResult(answer = NO_DATA_ANSWER, context = emptyList())
        }
        val (contextText, reducePrompt) = input
        val promptTokens = tokenCount(reducePrompt)
        callbacks.forEach { it.onReduceResponseStart(contextText) }
        val answerText = streamAnswer(reducePrompt, question, reduceModel)
        val parsed = JsonAnswerParser.parse(answerText)
        val outputTokens = tokenCount(parsed.raw)
        callbacks.forEach { it.onReduceResponseEnd(answerText) }
        return QueryResult(
            answer = parsed.raw,
            context = emptyList(),
            contextRecords = emptyMap(),
            llmCalls = 1,
            promptTokens = promptTokens,
            outputTokens = outputTokens,
            followUpQueries = parsed.followUps,
            score = parsed.score,
            llmCallsCategories = mapOf("reduce" to 1),
            promptTokensCategories = mapOf("reduce" to promptTokens),
            outputTokensCategories = mapOf("reduce" to outputTokens),
            contextText = contextText,
        )
    }

    /**
     * Extracts point objects from a JSON response into a list of Point values.
     *
     * Parses the top-level JSON for a "points" array and converts each entry with a "description"
     * string and optional numeric "score" into a Point. Entries missing a description are skipped;
     * missing or non-numeric scores are treated as 0. If the response is not valid JSON or lacks a
     * usable "points" array, an empty list is returned.
     *
     * @return A list of parsed Point objects, or an empty list if parsing fails or no valid points are found.
     */
    private fun parsePoints(response: String): List<Point> {
        return runCatching {
            val element = Json.parseToJsonElement(unwrapJsonResponse(response))
            val points = (element as? JsonObject)?.get("points") as? JsonArray ?: return emptyList()
            points.mapNotNull { item ->
                val obj = item as? JsonObject ?: return@mapNotNull null
                val desc = obj["description"]?.jsonPrimitive?.content ?: return@mapNotNull null
                val score = obj["score"]?.jsonPrimitive?.content?.toIntOrNull() ?: 0
                Point(description = desc, score = score)
            }
        }.getOrElse { emptyList() }
    }

    /**
     * Count the number of tokens in the given text using the configured encoding.
     *
     * @return The number of tokens in the given text.
     */
    private fun tokenCount(text: String): Int = encoding.countTokensOrdinary(text)

    /**
     * Sends a prompt to the streaming model, collects streamed tokens, and returns the full response.
     *
     * Streams partial tokens to registered callbacks as they arrive and awaits completion without blocking threads.
     *
     * @param prompt The text prompt to send to the streaming model.
     * @return The concatenated full response produced by the streaming model.
     */
    private suspend fun streamAnswer(
        systemPrompt: String,
        userMessage: String,
        model: OpenAiStreamingChatModel = streamingModel,
    ): String {
        val builder = StringBuilder()
        val future = CompletableFuture<String>()
        // The SDK supplies its cancellation handle with the first partial response.
        val handle = CompletableFuture<StreamingHandle?>()
        model.chat(
            listOf(
                SystemMessage(systemPrompt),
                UserMessage(userMessage),
            ),
            object : StreamingChatResponseHandler {
                override fun onPartialResponse(
                    partialResponse: PartialResponse,
                    context: PartialResponseContext,
                ) {
                    handle.complete(context.streamingHandle())
                    if (!future.isCancelled) onPartialResponse(partialResponse.text())
                }

                override fun onPartialResponse(partialResponse: String) {
                    builder.append(partialResponse)
                    callbacks.forEach { it.onLLMNewToken(partialResponse) }
                }

                override fun onCompleteResponse(response: ChatResponse) {
                    handle.complete(null)
                    future.complete(builder.toString().ifEmpty { response.aiMessage().text().orEmpty() })
                }

                override fun onError(error: Throwable) {
                    handle.complete(null)
                    future.completeExceptionally(error)
                }
            },
        )
        return try {
            future.await()
        } catch (cancelled: kotlinx.coroutines.CancellationException) {
            kotlinx.coroutines.withContext(kotlinx.coroutines.NonCancellable) { handle.await()?.cancel() }
            throw cancelled
        }
    }

    /**
     * Streams the reduce-phase answer for the given question as incremental text chunks produced by the LLM.
     *
     * Builds context from the provided conversation history and selected reports, runs the map phase over context
     * chunks, extracts and composes key points, and then streams the reduce prompt's response tokens as they arrive.
     *
     * @param question The user's question to answer.
     * @param conversationHistory Ordered list of prior conversation turns to include in the context (optional).
     * @return A Flow<String> that emits partial response strings representing incremental LLM output; the
     * complete answer
     *         is the concatenation of all emitted chunks, and the flow completes when the reduce response finishes.
     */
    @Suppress("LongMethod", "CyclomaticComplexMethod")
    fun streamSearch(
        question: String,
        conversationHistory: List<String> = emptyList(),
    ): Flow<String> =
        callbackFlow {
            val contextResult = buildContextChunks(question, conversationHistory)
            callbacks.forEach { it.onContext(contextResult.contextRecords) }
            callbacks.forEach { it.onMapResponseStart(contextResult.chunks) }

            val mapResponses =
                coroutineScope {
                    contextResult.chunks.map { chunk -> async { requestSlots.withPermit { mapStep(question, chunk) } } }.awaitAll()
                }
            callbacks.forEach { it.onMapResponseEnd(mapResponses) }

            val input = buildReductionInput(mapResponses)
            if (input == null) {
                callbacks.forEach { it.onReduceResponseStart("") }
                callbacks.forEach { it.onReduceResponseEnd(NO_DATA_ANSWER) }
                trySend(NO_DATA_ANSWER)
                close()
                return@callbackFlow
            }
            val (contextText, reducePrompt) = input
            callbacks.forEach { it.onReduceResponseStart(contextText) }
            val builder = StringBuilder()
            reduceModel.chat(
                listOf(
                    SystemMessage(reducePrompt),
                    UserMessage(question),
                ),
                object : StreamingChatResponseHandler {
                    override fun onPartialResponse(partialResponse: String) {
                        builder.append(partialResponse)
                        callbacks.forEach { it.onLLMNewToken(partialResponse) }
                        trySend(partialResponse)
                    }

                    override fun onCompleteResponse(response: ChatResponse) {
                        if (builder.isEmpty()) {
                            response.aiMessage().text()?.takeIf(String::isNotEmpty)?.let {
                                builder.append(it)
                                trySend(it)
                            }
                        }
                        callbacks.forEach { it.onReduceResponseEnd(builder.toString()) }
                        close()
                    }

                    override fun onError(error: Throwable) {
                        close(error)
                    }
                },
            )
            awaitClose {}
        }.buffer(Channel.UNLIMITED)

    private fun buildReductionInput(mapResponses: List<QueryResult>): Pair<String, String>? {
        val points =
            mapResponses
                .flatMapIndexed { index, result ->
                    parsePoints(result.answer).filter { it.score > 0 }.map { point ->
                        point.copy(description = "----Analyst ${index + 1}----\nImportance Score: ${point.score}\n${point.description}")
                    }
                }.sortedByDescending { it.score }
        val evidence = mutableListOf<String>()
        var usedTokens = 0
        for (point in points) {
            val pointTokens = tokenCount(point.description)
            if (usedTokens + pointTokens > maxDataTokens) break
            evidence += point.description
            usedTokens += pointTokens
        }
        if (evidence.isEmpty() && !allowGeneralKnowledge) return null
        val context = evidence.joinToString("\n\n")
        val prompt =
            reduceSystemPrompt
                .renderQueryPrompt("report_data" to context, "response_type" to responseType, "max_length" to reduceMaxLength)
                .let { if (allowGeneralKnowledge) "$it\n$generalKnowledgeInstruction" else it }
        return context to prompt
    }

    private fun shuffleLikePython(reports: List<CommunityReport>): List<CommunityReport> {
        // Python seeds MT19937 with the seed's unsigned magnitude and draws bounded indices by rejection.
        val random = MersenneTwister(intArrayOf(abs(reportShuffleSeed.toLong()).toInt()))
        val shuffled = reports.toMutableList()
        for (index in shuffled.lastIndex downTo 1) {
            val bound = index + 1
            val shift = Integer.numberOfLeadingZeros(bound)
            var candidate: Int
            do {
                candidate = random.nextInt().ushr(shift)
            } while (candidate >= bound)
            swap(shuffled, index, candidate)
        }
        return shuffled
    }

    private data class ReportRow(
        val text: String,
        val record: MutableMap<String, String>,
        val weight: Double,
        val rank: Double,
    )

    private data class Point(
        val description: String,
        val score: Int,
    )

    companion object {
        private const val NO_DATA_ANSWER = "I am sorry but I am unable to answer this question given the provided data."

        internal val DEFAULT_COMMUNITY_RATING_PROMPT =
            loadQueryPrompt("global_search_rating_system_prompt")

        internal val DEFAULT_MAP_SYSTEM_PROMPT: String =
            loadQueryPrompt("global_search_map_system_prompt")

        internal val DEFAULT_REDUCE_SYSTEM_PROMPT: String =
            loadQueryPrompt("global_search_reduce_system_prompt")

        internal val DEFAULT_GENERAL_KNOWLEDGE_INSTRUCTION: String =
            loadQueryPrompt("global_search_general_knowledge_prompt")
    }
}
