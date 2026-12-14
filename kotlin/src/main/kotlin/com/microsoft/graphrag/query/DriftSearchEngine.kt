package com.microsoft.graphrag.query

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.Encoding
import com.knuddels.jtokkit.api.EncodingType
import com.microsoft.graphrag.fittingPrefix
import com.microsoft.graphrag.index.CommunityReport
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.request.ResponseFormat
import dev.langchain4j.model.chat.request.ResponseFormatType
import dev.langchain4j.model.chat.request.json.JsonArraySchema
import dev.langchain4j.model.chat.request.json.JsonObjectSchema
import dev.langchain4j.model.chat.request.json.JsonSchema
import dev.langchain4j.model.chat.request.json.JsonStringSchema
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler
import dev.langchain4j.model.embedding.EmbeddingModel
import dev.langchain4j.model.openai.OpenAiStreamingChatModel
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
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
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import java.util.concurrent.CompletableFuture
import kotlin.math.sqrt

/**
 * Result of a DRIFT-style search.
 *
 * @property answer Final answer produced by the reducer or last action.
 * @property actions Action-level query results produced during planning.
 * @property llmCalls Total LLM calls across all stages.
 * @property promptTokens Total prompt tokens across all stages.
 * @property outputTokens Total output tokens across all stages.
 * @property llmCallsCategories LLM calls grouped by stage.
 * @property promptTokensCategories Prompt token counts grouped by stage.
 * @property outputTokensCategories Output token counts grouped by stage.
 * @property contextRecords Structured context records emitted during planning.
 * @property contextText Human-readable context text constructed from actions.
 */
data class DriftSearchResult(
    val answer: String,
    val actions: List<QueryResult>,
    val llmCalls: Int,
    val promptTokens: Int,
    val outputTokens: Int,
    val llmCallsCategories: Map<String, Int>,
    val promptTokensCategories: Map<String, Int>,
    val outputTokensCategories: Map<String, Int>,
    val contextRecords: Map<String, List<Map<String, String>>> = emptyMap(),
    val contextText: String = "",
    val graph: DriftGraph = DriftGraph(emptyList(), emptyList()),
)

private data class DriftNode(
    val id: Int,
    val query: String,
    val parentId: Int?,
    val type: NodeType,
    var result: QueryResult? = null,
    var priority: Double? = null,
) {
    enum class NodeType {
        PRIMER,
        FOLLOW_UP,
        PROVIDED,
    }
}

private class DriftSearchState(
    private val scorer: ((String) -> Double?)?,
) {
    private val nodes = mutableListOf<DriftNode>()
    private val pending = ArrayDeque<Int>()
    private val seenQueries = mutableMapOf<String, Int>()
    private val edges = mutableListOf<DriftGraphEdge>()
    private var nextId = 0

    fun addPrimer(
        query: String,
        primerResult: QueryResult,
        followUps: List<String>,
    ) {
        val node = DriftNode(nextId++, query, null, DriftNode.NodeType.PRIMER, primerResult)
        nodes += node
        seenQueries[query] = node.id
        enqueueFollowUps(node.id, followUps.ifEmpty { primerResult.followUpQueries })
    }

    private fun enqueueFollowUps(
        parentId: Int,
        followUps: List<String>,
    ) {
        for (query in followUps) {
            val target =
                seenQueries.getOrPut(query) {
                    val node = DriftNode(nextId++, query, parentId, DriftNode.NodeType.FOLLOW_UP)
                    nodes += node
                    pending.add(node.id)
                    node.id
                }
            edges += DriftGraphEdge(parentId, target)
        }
    }

    /**
     * Indicates whether there are any pending nodes that have not yet produced a result.
     *
     * @return `true` if at least one pending node's result is null, `false` otherwise.
     */
    fun hasPending(): Boolean = pending.any { id -> findNode(id)?.result == null }

    /**
     * Dequeues up to `limit` pending action nodes and returns those that still lack results.
     *
     * This removes inspected node ids from the internal pending queue; nodes whose `result`
     * is non-null are skipped and not included in the returned list.
     *
     * @param limit Maximum number of pending nodes with null results to return.
     * @return Up to `limit` pending nodes, ordered by score when a scorer is supplied.
     */
    fun nextActions(limit: Int): List<DriftNode> {
        val ready = pending.mapNotNull(::findNode).filter { it.result == null }
        val ranked =
            if (scorer == null) {
                ready.shuffled()
            } else {
                ready.forEach { it.priority = scorer.invoke(it.query)?.takeIf(Double::isFinite) }
                ready.sortedByDescending { it.priority ?: Double.NEGATIVE_INFINITY }
            }
        val chosen = ranked.take(limit)
        val selectedIds = chosen.mapTo(hashSetOf()) { it.id }
        pending.removeAll(selectedIds)
        return chosen
    }

    /**
     * Assigns a query result to the given node and enqueues any follow-up queries from that result.
     *
     * @param node The node to attach the result to.
     * @param result The query result whose follow-up queries will be enqueued.
     */
    fun markResult(
        node: DriftNode,
        result: QueryResult,
    ) {
        node.result = result
        enqueueFollowUps(node.id, result.followUpQueries)
    }

    /**
     * Collects completed query results from all nodes.
     *
     * @return A list of `QueryResult` objects for nodes that have a non-null result, in the order the nodes were added.
     */
    fun completedResults(): List<QueryResult> = nodes.mapNotNull { it.result }

    /**
     * Builds a textual context of all completed nodes in ascending id order.
     *
     * Each completed node is rendered as a block with a header `----<Label> (id=<id>)----`,
     * followed by `Query: <query>`, an optional `Score: <score>` line if present, and the node answer.
     *
     * @return A single string containing all node blocks separated by blank lines.
     */
    fun contextText(): String {
        val ordered = nodes.filter { it.result != null }.sortedBy { it.id }
        return ordered.joinToString("\n\n") { node ->
            buildString {
                val label =
                    when (node.type) {
                        DriftNode.NodeType.PRIMER -> "Primer"
                        DriftNode.NodeType.PROVIDED -> "Provided Follow-up"
                        DriftNode.NodeType.FOLLOW_UP -> "Follow-up"
                    }
                append("----$label (id=${node.id})----\n")
                append("Query: ${node.query}\n")
                node.result?.score?.let { append("Score: $it\n") }
                append(node.result?.answer ?: "")
            }
        }
    }

    /**
     * Builds structured records for all nodes, suitable for downstream consumption or telemetry.
     *
     * Each record describes a node's id, parent, query text, node type, score, and whether it contributed to
     * the context; includes the node's answer when present.
     *
     * @return A map with the key `"actions"` mapping to a list of mutable maps. Each map contains:
     *  - `"id"`: node id as a string
     *  - `"parent_id"`: parent id as a string or empty string if none
     *  - `"query"`: the node's query text
     *  - `"type"`: node type name in lowercase (`"primer"`, `"follow_up"`, or `"provided"`)
     *  - `"score"`: node result score as a string or empty string if unavailable
     *  - `"in_context"`: `"true"` if the node has a result, `"false"` otherwise
     *  - optional `"answer"`: the node's answer text when a result exists
     */
    fun contextRecords(): Map<String, List<MutableMap<String, String>>> {
        val actionRecords =
            nodes.map { node ->
                mutableMapOf(
                    "id" to node.id.toString(),
                    "parent_id" to (node.parentId?.toString() ?: ""),
                    "query" to node.query,
                    "type" to node.type.name.lowercase(),
                    "score" to (node.result?.score?.toString() ?: ""),
                    "in_context" to if (node.result != null) "true" else "false",
                ).apply {
                    node.result?.answer?.let { this["answer"] = it }
                }
            }
        return mapOf("actions" to actionRecords.toMutableList())
    }

    fun graph(): DriftGraph =
        DriftGraph(
            nodes =
                nodes.map { node ->
                    val result = node.result
                    DriftGraphNode(
                        query = node.query,
                        answer = result?.answer?.let { JsonAnswerParser.parse(it).response },
                        score = result?.score?.takeIf(Double::isFinite) ?: node.priority,
                        metadata =
                            DriftGraphMetadata(
                                contextData = result?.contextRecords.orEmpty(),
                                contextText = result?.contextText.orEmpty(),
                                llmCalls = result?.llmCalls ?: 0,
                                promptTokens = result?.promptTokens ?: 0,
                                outputTokens = result?.outputTokens ?: 0,
                            ),
                        id = node.id,
                    )
                },
            edges = edges.toList(),
        )

    /**
     * Locate a node by its identifier.
     *
     * @param id The node's numeric identifier.
     * @return The matching [DriftNode], or `null` if no node with the given id exists.
     */
    private fun findNode(id: Int): DriftNode? = nodes.firstOrNull { it.id == id }
}

private data class PlannerResult(
    val state: DriftSearchState,
    val primerResult: QueryResult,
    val localResults: List<QueryResult>,
    val contextText: String,
    val contextRecords: Map<String, List<MutableMap<String, String>>>,
    val llmCalls: Int,
    val promptTokens: Int,
    val outputTokens: Int,
)

/**
 * Simplified DRIFT-style search that mirrors the Python DRIFTSearch skeleton:
 * 1) Run a primer global search over community reports.
 * 2) Use the primer's follow-up queries to run local searches.
 * 3) Aggregate answers and usage accounting.
 *
 * NOTE: This is a faithful structural port but uses existing GlobalSearchEngine and LocalQueryEngine.
 */
@Suppress("LongParameterList")
class DriftSearchEngine(
    private val streamingModel: OpenAiStreamingChatModel,
    private val communityReports: List<CommunityReport>,
    private val globalSearchEngine: GlobalSearchEngine? = null,
    private val localQueryEngine: LocalQueryEngine,
    private val primerSystemPrompt: String = DEFAULT_DRIFT_PRIMER_PROMPT,
    private val reduceSystemPrompt: String = DEFAULT_DRIFT_REDUCE_PROMPT,
    private val responseType: String = "Multiple Paragraphs",
    private val callbacks: List<QueryCallbacks> = emptyList(),
    private val encoding: Encoding = Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE),
    private val maxIterations: Int = 3,
    private val reportEmbeddings: Map<Int, List<Double>> = emptyMap(),
    private val embeddingModel: EmbeddingModel? = null,
    private val primerReportLimit: Int = 5,
    private val primerFolds: Int = 1,
    concurrency: Int = 32,
    private val maxDataTokens: Int = 12_000,
    private val primerModel: OpenAiStreamingChatModel = streamingModel,
    private val reduceModel: OpenAiStreamingChatModel = streamingModel,
    private val reportVectorSearch: ((List<Double>, Int, Set<String>) -> List<Pair<String, Double>>)? = null,
    private val actionScorer: ((String) -> Double?)? = null,
) {
    private val requestSlots = Semaphore(concurrency)

    init {
        require(maxIterations >= 0 && primerReportLimit > 0 && primerFolds > 0 && maxDataTokens > 0) {
            "DRIFT search requires positive report, fold and token limits and a nonnegative depth."
        }
    }

    private val logger = KotlinLogging.logger {}

    /**
     * Performs a DRIFT-style search for the given question, producing a final answer, collected action results,
     * and usage accounting.
     *
     * Notifies configured callbacks with planner context records, runs a reduction step over accumulated
     * context, and aggregates LLM call and token usage by stage.
     *
     * @param question The user question to answer.
     * @param followUpQueries Optional initial follow-up queries to seed the planner.
     * @return A DriftSearchResult containing the final answer (or the last action's answer if the reducer is
     * blank), the list of action results, context text and records, and aggregated LLM call and token metrics
     * broken down by stage.
     */
    suspend fun search(
        question: String,
        followUpQueries: List<String> = emptyList(),
        reduce: Boolean = true,
    ): DriftSearchResult {
        val planner = runPlanner(question, followUpQueries)
        val graph = planner.state.graph()
        callbacks.forEach {
            it.onContext(planner.contextRecords)
            it.onDriftGraph(graph)
        }

        val reduceResult =
            if (reduce) {
                reduce(question, reductionContext(graph))
            } else {
                QueryResult(answer = graph.toJson(), context = emptyList())
            }

        val primerCalls = planner.primerResult.llmCalls
        val primerPromptTokens = planner.primerResult.promptTokens
        val primerOutputTokens = planner.primerResult.outputTokens

        val localCalls = planner.localResults.sumOf { it.llmCalls }
        val localPromptTokens = planner.localResults.sumOf { it.promptTokens }
        val localOutputTokens = planner.localResults.sumOf { it.outputTokens }

        val llmCallsCategories =
            mapOf(
                "primer" to primerCalls,
                "local" to localCalls,
                "reduce" to reduceResult.llmCalls,
            )
        val promptTokensCategories =
            mapOf(
                "primer" to primerPromptTokens,
                "local" to localPromptTokens,
                "reduce" to reduceResult.promptTokens,
            )
        val outputTokensCategories =
            mapOf(
                "primer" to primerOutputTokens,
                "local" to localOutputTokens,
                "reduce" to reduceResult.outputTokens,
            )

        val totalLlmCalls = llmCallsCategories.values.sum()
        val totalPromptTokens = promptTokensCategories.values.sum()
        val totalOutputTokens = outputTokensCategories.values.sum()

        val allActions = planner.state.completedResults()
        val finalAnswer = reduceResult.answer.ifBlank { allActions.lastOrNull()?.answer ?: "" }

        return DriftSearchResult(
            answer = finalAnswer,
            actions = allActions,
            llmCalls = totalLlmCalls,
            promptTokens = totalPromptTokens,
            outputTokens = totalOutputTokens,
            llmCallsCategories = llmCallsCategories,
            promptTokensCategories = promptTokensCategories,
            outputTokensCategories = outputTokensCategories,
            contextRecords = planner.contextRecords.toImmutableContextRecords(),
            contextText = planner.contextText,
            graph = graph,
        )
    }

    /**
     * Executes the planning phase: runs the primer (with fallback), expands and executes local follow-up
     * queries up to the iteration limit, and assembles planner state and usage totals.
     *
     * @param question The main user question driving the primer and local queries.
     * @param followUpQueries Optional actions to use in place of the primer follow-up queries.
     * @return A PlannerResult containing the constructed DriftSearchState, the primer result, collected local
     * results, merged context text and records, and aggregated LLM usage counters (llmCalls, promptTokens,
     * outputTokens).
     */
    private suspend fun runPlanner(
        question: String,
        followUpQueries: List<String>,
    ): PlannerResult {
        require(question.isNotEmpty()) { "DRIFT Search query cannot be empty." }
        var totalLlmCalls = 0
        var totalPromptTokens = 0
        var totalOutputTokens = 0

        val primer =
            runCatching { primerSearch(question, followUpQueries) }
                .getOrElse { error ->
                    if (error is CancellationException || globalSearchEngine == null) throw error
                    logger.warn(error) { "Primer search failed, using fallback" }
                    buildPrimerFallback(question)
                }
        totalLlmCalls += primer.llmCalls
        totalPromptTokens += primer.promptTokens
        totalOutputTokens += primer.outputTokens

        val state = DriftSearchState(actionScorer)
        state.addPrimer(question, primer, followUpQueries)

        val localResults = mutableListOf<QueryResult>()
        var iteration = 0
        while (state.hasPending() && iteration < maxIterations) {
            val batch = state.nextActions(primerReportLimit)
            if (batch.isEmpty()) break
            val results =
                coroutineScope {
                    batch
                        .map { node ->
                            async {
                                requestSlots.withPermit {
                                    try {
                                        localQueryEngine.answer(
                                            node.query,
                                            responseType,
                                            driftQuery = question,
                                            driftFollowups = primerReportLimit,
                                        )
                                    } catch (e: kotlinx.coroutines.CancellationException) {
                                        throw e
                                    } catch (error: Exception) {
                                        logger.warn(error) { "DRIFT local action failed for node ${node.id}" }
                                        null
                                    }
                                }
                            }
                        }.awaitAll()
                }
            for ((node, local) in batch.zip(results)) {
                if (local == null) continue
                state.markResult(node, local)
                localResults += local
                totalLlmCalls += local.llmCalls
                totalPromptTokens += local.promptTokens
                totalOutputTokens += local.outputTokens
            }
            iteration++
        }

        val contextText = truncateContext(state.contextText())
        val mergedRecords = mutableMapOf<String, MutableList<MutableMap<String, String>>>()

        fun mergeRecords(source: Map<String, List<Map<String, String>>>) {
            source.forEach { (key, records) ->
                val dest = mergedRecords.getOrPut(key) { mutableListOf() }
                dest += records.map { it.toMutableMap() }
            }
        }
        mergeRecords(state.contextRecords())
        mergeRecords(primer.contextRecords)
        localResults.forEach { mergeRecords(it.contextRecords) }
        val contextRecords = mergedRecords.mapValues { (_, rows) -> rows.distinct() }
        return PlannerResult(
            state = state,
            primerResult = primer,
            localResults = localResults,
            contextText = contextText,
            contextRecords = contextRecords,
            llmCalls = totalLlmCalls,
            promptTokens = totalPromptTokens,
            outputTokens = totalOutputTokens,
        )
    }

    /**
     * Streams a DRIFT-style search that first emits completed local action answers and then streams the
     * reduce-phase response.
     *
     * Runs planning synchronously, emits each non-blank completed action answer, then starts a streaming reduce
     * prompt and emits partial tokens as they arrive. The flow closes when the reduce response completes and
     * will close with an error if the streaming model reports an error.
     *
     * @param question The user's question to answer.
     * @param followUpQueries Optional initial follow-up queries to seed the planner.
     * @return A cold flow of the final reduction tokens. Planner actions remain available through callbacks.
     */
    fun streamSearch(
        question: String,
        followUpQueries: List<String> = emptyList(),
    ): Flow<String> =
        callbackFlow {
            val planner = runPlanner(question, followUpQueries)
            val graph = planner.state.graph()
            callbacks.forEach {
                it.onContext(planner.contextRecords)
                it.onDriftGraph(graph)
            }
            val contextText = reductionContext(graph)
            val prompt = reduceSystemPrompt.renderQueryPrompt("context_data" to contextText, "response_type" to responseType)
            callbacks.forEach { it.onReduceResponseStart(contextText) }
            val reduceBuilder = StringBuilder()
            reduceModel.chat(
                listOf(
                    SystemMessage(prompt),
                    UserMessage(question),
                ),
                object : StreamingChatResponseHandler {
                    override fun onPartialResponse(partialResponse: String) {
                        reduceBuilder.append(partialResponse)
                        callbacks.forEach { it.onLLMNewToken(partialResponse) }
                        trySend(partialResponse)
                    }

                    override fun onCompleteResponse(response: ChatResponse) {
                        if (reduceBuilder.isEmpty()) {
                            response.aiMessage().text()?.takeIf(String::isNotEmpty)?.let {
                                reduceBuilder.append(it)
                                trySend(it)
                            }
                        }
                        callbacks.forEach { it.onReduceResponseEnd(reduceBuilder.toString()) }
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
     * Sends a reduce prompt (including provided context and the user question) to the streaming model and
     * returns a QueryResult representing the reduce-phase response.
     *
     * @param question The user's question to include in the reduce prompt.
     * @param contextText The textual context assembled from prior planner/local results to include in the prompt.
     * @return A QueryResult containing the reduce-phase answer, empty context lists/records, the supplied
     * contextText, and usage counts (llmCalls, promptTokens, outputTokens) categorized under "reduce". The
     * `answer` will be an empty string if the streaming model fails or an error occurs while collecting the
     * response.
     */
    private suspend fun reduce(
        question: String,
        contextText: String,
    ): QueryResult {
        val prompt = reduceSystemPrompt.renderQueryPrompt("context_data" to contextText, "response_type" to responseType)
        val promptTokens = encoding.countTokens(prompt)
        val builder = StringBuilder()
        val future = CompletableFuture<String>()
        callbacks.forEach { it.onReduceResponseStart(contextText) }
        reduceModel.chat(
            listOf(
                SystemMessage(prompt),
                UserMessage(question),
            ),
            object : StreamingChatResponseHandler {
                override fun onPartialResponse(partialResponse: String) {
                    builder.append(partialResponse)
                }

                override fun onCompleteResponse(response: ChatResponse) {
                    future.complete(builder.toString().ifEmpty { response.aiMessage().text().orEmpty() })
                }

                override fun onError(error: Throwable) {
                    future.completeExceptionally(error)
                }
            },
        )
        val answer = future.await()
        val parsed = JsonAnswerParser.parse(answer)
        val outputTokens = encoding.countTokens(parsed.raw)
        callbacks.forEach { it.onReduceResponseEnd(answer) }
        return QueryResult(
            answer = parsed.raw,
            context = emptyList(),
            contextRecords = emptyMap(),
            contextText = contextText,
            llmCalls = 1,
            promptTokens = promptTokens,
            outputTokens = outputTokens,
            followUpQueries = parsed.followUps,
            score = parsed.score,
            llmCallsCategories = mapOf("reduce" to 1),
            promptTokensCategories = mapOf("reduce" to promptTokens),
            outputTokensCategories = mapOf("reduce" to outputTokens),
        )
    }

    /**
     * Produces an initial "primer" result for the given question by consulting community reports and generating
     * an initial answer, follow-up queries, and usage metrics for the primer stage.
     *
     * @param question The user's question to prime the search.
     * @param suppliedQueries User-supplied actions available if the primer generates no follow-ups.
     * @return A QueryResult containing the primer answer, extracted follow-up queries, optional score,
     *         text and record-based context derived from community reports, and token/LLM call accounting
     *         categorized under the "primer" stage.
     */
    private suspend fun primerSearch(
        question: String,
        suppliedQueries: List<String>,
    ): QueryResult {
        val context = buildPrimerContext(question)
        val groups = minOf(primerFolds, context.reportTexts.size).coerceAtLeast(1)
        val folds =
            List(groups) { index ->
                val size = context.reportTexts.size / groups
                val extra = context.reportTexts.size % groups
                val from = index * size + minOf(index, extra)
                val to = (index + 1) * size + minOf(index + 1, extra)
                context.reportTexts.subList(from, to).joinToString("\n\n")
            }
        val prompts =
            folds.map { text ->
                primerSystemPrompt
                    .renderQueryPrompt("query" to question, "community_reports" to truncateContext(text))
            }
        val outputs =
            coroutineScope {
                prompts.map { prompt -> async { requestSlots.withPermit { complete(prompt, primerModel) } } }.awaitAll()
            }
        val parsed = outputs.mapNotNull(::parsePrimer)
        val answers = parsed.mapNotNull { it.answer }
        val followUps = parsed.flatMap { it.followUps }
        check(answers.isNotEmpty()) { "DRIFT primer produced no intermediate answers." }
        check(followUps.isNotEmpty() || suppliedQueries.isNotEmpty()) { "DRIFT primer produced no follow-up queries." }
        return QueryResult(
            answer = answers.joinToString("\n\n"),
            context = emptyList(),
            contextRecords = mapOf("reports" to context.records),
            contextText = truncateContext(context.reportTexts.joinToString("\n\n")),
            followUpQueries = followUps,
            score = parsed.mapNotNull { it.score }.takeIf { it.isNotEmpty() }?.average(),
            llmCalls = prompts.size + context.expansionCalls,
            promptTokens = prompts.sumOf(encoding::countTokensOrdinary) + context.expansionPromptTokens,
            outputTokens = outputs.sumOf(encoding::countTokensOrdinary) + context.expansionOutputTokens,
        )
    }

    private suspend fun complete(
        prompt: String,
        model: OpenAiStreamingChatModel = streamingModel,
    ): String {
        val builder = StringBuilder()
        val future = CompletableFuture<String>()
        model.chat(
            prompt,
            object : StreamingChatResponseHandler {
                override fun onPartialResponse(partialResponse: String) {
                    builder.append(partialResponse)
                }

                override fun onCompleteResponse(response: ChatResponse) {
                    future.complete(builder.toString().ifEmpty { response.aiMessage().text().orEmpty() })
                }

                override fun onError(error: Throwable) {
                    future.completeExceptionally(error)
                }
            },
        )
        return future.await()
    }

    private fun reductionContext(graph: DriftGraph): String {
        val answers = mutableListOf<String>()
        for (node in graph.nodes) {
            val answer = node.answer?.takeIf(String::isNotBlank) ?: continue
            val value = pythonStringLiteral(answer)
            if (encoding.countTokensOrdinary((answers + value).joinToString(", ", "[", "]")) <= maxDataTokens) {
                answers += value
            }
        }
        if (answers.isEmpty()) {
            val first = graph.nodes.firstNotNullOfOrNull { it.answer?.takeIf(String::isNotBlank) }.orEmpty()
            val prefix = fittingPrefix(first) { encoding.countTokensOrdinary("[" + pythonStringLiteral(it) + "]") <= maxDataTokens }
            if (prefix.isNotEmpty()) answers += pythonStringLiteral(prefix)
        }
        return answers.joinToString(", ", "[", "]")
    }

    private fun pythonStringLiteral(text: String): String {
        val quote = if ('\'' in text && '"' !in text) '"' else '\''
        return buildString {
            append(quote)
            for (character in text) {
                when (character) {
                    quote, '\\' -> {
                        append('\\').append(character)
                    }

                    '\n' -> {
                        append("\\n")
                    }

                    '\r' -> {
                        append("\\r")
                    }

                    '\t' -> {
                        append("\\t")
                    }

                    else -> {
                        if (character.isISOControl()) {
                            append("\\x").append(character.code.toString(16).padStart(2, '0'))
                        } else {
                            append(character)
                        }
                    }
                }
            }
            append(quote)
        }
    }

    private fun truncateContext(text: String): String = encoding.decode(encoding.encodeOrdinary(text, maxDataTokens).tokens)

    /**
     * Builds a compact primer context from the top community reports.
     *
     * Produces the top related report texts and a list of record
     * maps for all reports indicating whether each was included in the text.
     *
     * @param question Query used to rank reports with stored embeddings.
     * @return A [PrimerContext] containing `text` with selected report summaries and `records` where each map
     * contains keys: `"id"`, `"community_id"`, `"title"`, `"rank"`, and `"in_context"` (`"true"` if the report
     * appears in the `text`, otherwise `"false"`).
     */
    private suspend fun buildPrimerContext(question: String): PrimerContext {
        require(communityReports.isNotEmpty()) { "DRIFT search requires at least one community report." }
        val model = embeddingModel?.takeIf { reportVectorSearch != null || communityReports.any { it.communityId in reportEmbeddings } }
        val expansionPrompt =
            model?.let {
                val report = communityReports.random()
                val template = report.fullContent ?: report.summary
                "Create a hypothetical answer to the following query: $question\n\n\n" +
                    "                  Format it to follow the structure of the template below:\n\n\n" +
                    "                  $template\n\"\n" +
                    "                  Ensure that the hypothetical answer does not reference new named entities that are not present in the original query."
            }
        val expanded = expansionPrompt?.let { requestSlots.withPermit { complete(it) } }
        val query =
            model?.let {
                withContext(Dispatchers.IO) { it.embedQuery(expanded.orEmpty().ifEmpty { question }) }
            }
        val sorted =
            if (query == null || reportVectorSearch != null) {
                communityReports.sortedByDescending { it.rank ?: 0.0 }
            } else {
                val scored =
                    communityReports.mapNotNull { report ->
                        val vector = reportEmbeddings[report.communityId] ?: return@mapNotNull null
                        if (vector.size != query.size) return@mapNotNull null
                        val similarity = cosine(query, vector)
                        report.takeIf { similarity.isFinite() }?.let { it to similarity }
                    }
                check(scored.isNotEmpty()) { "DRIFT query embedding is incompatible with the community report embeddings." }
                scored.sortedByDescending { it.second }.map { it.first }
            }
        val remoteReports =
            reportVectorSearch?.let { search ->
                val vector = checkNotNull(query) { "Remote DRIFT report retrieval requires an embedding model." }
                val byId = communityReports.associateBy { it.id ?: it.communityId.toString() }
                withContext(Dispatchers.IO) {
                    try {
                        search(vector.map(Float::toDouble), primerReportLimit, byId.keys).mapNotNull { (id, _) -> byId[id] }
                    } catch (error: IncompleteReportScan) {
                        logger.warn(error) { "Using ranked reports after incomplete remote vector retrieval" }
                        sorted.take(primerReportLimit)
                    }
                }
            }
        val selected = remoteReports ?: sorted.take(primerReportLimit)
        val texts =
            selected.map { report ->
                report.fullContent ?: report.summary
            }
        val records =
            (sorted + communityReports).distinctBy { it.communityId }.map { report ->
                val id = report.id ?: report.shortId ?: report.communityId.toString()
                mutableMapOf(
                    "id" to id,
                    "community_id" to report.communityId.toString(),
                    "title" to (report.title ?: report.communityId.toString()),
                    "rank" to (report.rank?.toString() ?: ""),
                    "in_context" to if (report in selected) "true" else "false",
                )
            }
        return PrimerContext(
            texts,
            records,
            if (expansionPrompt == null) 0 else 1,
            expansionPrompt?.let(encoding::countTokensOrdinary) ?: 0,
            expanded?.let(encoding::countTokensOrdinary) ?: 0,
        )
    }

    private fun parsePrimer(raw: String): PrimerParsed? {
        val obj = runCatching { Json.parseToJsonElement(unwrapJsonResponse(raw)) }.getOrNull() as? JsonObject ?: return null
        val answer = (obj["intermediate_answer"] as? JsonPrimitive)?.takeIf { it.isString }?.contentOrNull
        val followUps =
            (obj["follow_up_queries"] as? JsonArray).orEmpty().mapNotNull {
                (it as? JsonPrimitive)?.takeIf { value -> value.isString }?.contentOrNull
            }
        val score = (obj["score"] as? JsonPrimitive)?.doubleOrNull?.takeIf(Double::isFinite)
        return PrimerParsed(answer, followUps, score)
    }

    private fun cosine(
        query: FloatArray,
        vector: List<Double>,
    ): Double {
        val dot = vector.indices.sumOf { query[it] * vector[it] }
        val norm = sqrt(query.sumOf { it.toDouble() * it } * vector.sumOf { it * it })
        return if (norm == 0.0) Double.NEGATIVE_INFINITY else dot / norm
    }

    private data class PrimerParsed(
        val answer: String?,
        val followUps: List<String>,
        val score: Double?,
    )

    private data class PrimerContext(
        val reportTexts: List<String>,
        val records: List<MutableMap<String, String>>,
        val expansionCalls: Int,
        val expansionPromptTokens: Int,
        val expansionOutputTokens: Int,
    )

    /**
     * Obtain a primer QueryResult by delegating to the configured global search engine or returning a default fallback.
     *
     * @param question The question used to perform the global search if a global search engine is configured.
     * @return A QueryResult created from the global search result preserving answer, context records, context
     * text, and usage counters when available; otherwise a QueryResult with the answer "No primer available."
     * and empty context.
     */
    private suspend fun buildPrimerFallback(question: String): QueryResult {
        val global = globalSearchEngine?.search(question)
        if (global != null) {
            return QueryResult(
                answer = global.answer,
                context = emptyList(),
                contextRecords = global.contextRecords,
                contextText = global.reduceContextText,
                llmCalls = global.llmCalls,
                promptTokens = global.promptTokens,
                outputTokens = global.outputTokens,
                llmCallsCategories = global.llmCallsCategories,
                promptTokensCategories = global.promptTokensCategories,
                outputTokensCategories = global.outputTokensCategories,
            )
        }
        return QueryResult("No primer available.", emptyList())
    }

    companion object {
        internal val PRIMER_RESPONSE_FORMAT: ResponseFormat =
            ResponseFormat
                .builder()
                .type(ResponseFormatType.JSON)
                .jsonSchema(
                    JsonSchema
                        .builder()
                        .name("PrimerResponse")
                        .rootElement(
                            JsonObjectSchema
                                .builder()
                                .addStringProperty("intermediate_answer")
                                .addIntegerProperty("score")
                                .addProperty(
                                    "follow_up_queries",
                                    JsonArraySchema.builder().items(JsonStringSchema.builder().build()).build(),
                                ).required("intermediate_answer", "score", "follow_up_queries")
                                .additionalProperties(false)
                                .build(),
                        ).build(),
                ).build()

        internal val DEFAULT_DRIFT_PRIMER_PROMPT =
            loadQueryPrompt("drift_search_primer_system_prompt")
        internal val DEFAULT_DRIFT_REDUCE_PROMPT =
            loadQueryPrompt("drift_search_reduce_system_prompt")
    }
}
