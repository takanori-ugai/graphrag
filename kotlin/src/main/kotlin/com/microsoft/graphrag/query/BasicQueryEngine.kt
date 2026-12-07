package com.microsoft.graphrag.query

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.Encoding
import com.knuddels.jtokkit.api.EncodingType
import com.microsoft.graphrag.index.TextEmbedding
import com.microsoft.graphrag.index.TextUnit
import com.microsoft.graphrag.index.VectorSearch
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler
import dev.langchain4j.model.embedding.EmbeddingModel
import dev.langchain4j.model.openai.OpenAiStreamingChatModel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.future.await
import java.util.concurrent.CompletableFuture

/**
 * Context chunk selected for a query.
 *
 * @property id Identifier of the chunk.
 * @property text Chunk text content.
 * @property score Relevance score for the chunk.
 */
data class QueryContextChunk(
    val id: String,
    val text: String,
    val score: Double,
)

/**
 * Aggregated result returned from a query engine.
 *
 * @property answer Raw answer text from the model.
 * @property context Context chunks used to produce the answer.
 * @property contextRecords Structured context records keyed by source.
 * @property contextText Human-readable context text used by reducers.
 * @property followUpQueries Follow-up queries suggested by the model.
 * @property score Optional relevance score from the model.
 * @property llmCalls Total LLM calls across stages.
 * @property promptTokens Total prompt tokens across stages.
 * @property outputTokens Total output tokens across stages.
 * @property llmCallsCategories LLM call counts grouped by stage.
 * @property promptTokensCategories Prompt token counts grouped by stage.
 * @property outputTokensCategories Output token counts grouped by stage.
 */
data class QueryResult(
    val answer: String,
    val context: List<QueryContextChunk>,
    val contextRecords: Map<String, List<Map<String, String>>> = emptyMap(),
    val contextText: String = "",
    val followUpQueries: List<String> = emptyList(),
    val score: Double? = null,
    val llmCalls: Int = 0,
    val promptTokens: Int = 0,
    val outputTokens: Int = 0,
    val llmCallsCategories: Map<String, Int> = emptyMap(),
    val promptTokensCategories: Map<String, Int> = emptyMap(),
    val outputTokensCategories: Map<String, Int> = emptyMap(),
)

/**
 * Basic search engine that mirrors the Python basic search flow: embed the question, build a token-budgeted CSV context
 * table, and ask the chat model while reporting usage and callback events.
 */
@Suppress("LongParameterList")
class BasicQueryEngine(
    private val streamingModel: OpenAiStreamingChatModel,
    embeddingModel: EmbeddingModel,
    vectorStore: VectorSearch,
    textUnits: List<TextUnit>,
    textEmbeddings: List<TextEmbedding>,
    private val topK: Int = 10,
    private val maxContextTokens: Int = 12_000,
    private val columnDelimiter: String = "|",
    private val callbacks: List<QueryCallbacks> = emptyList(),
    private val systemPrompt: String = DEFAULT_BASIC_SEARCH_SYSTEM_PROMPT,
    private val encoding: Encoding = Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE),
) {
    /**
     * Generates an answer to the given question using a token-budgeted contextual search and the streaming chat model.
     *
     * Builds a contextual prompt from retrieved context chunks, counts tokens, invokes context callbacks,
     * generates a response,
     * and returns the answer along with the selected context and token/LLM usage metadata.
     *
     * @param question The user question to answer.
     * @param responseType A response-type string inserted into the system prompt to control the style or format
     * of the reply.
     * @return A [QueryResult] containing the generated answer, the context chunks and records used, follow-up
     * queries (if any),
     *         and aggregated LLM call and token usage breakdowns.
     */
    suspend fun answer(
        question: String,
        responseType: String,
    ): QueryResult {
        val contextResult =
            contextBuilder.buildContext(
                query = question,
                k = topK,
                maxContextTokens = maxContextTokens,
            )
        callbacks.forEach { it.onContext(contextResult.contextRecords) }
        val prompt = buildPrompt(responseType, contextResult.contextText)
        val promptTokens = encoding.countTokens(prompt)
        val answerText = generate(prompt, question)
        val parsed = JsonAnswerParser.parse(answerText)
        val outputTokens = encoding.countTokens(parsed.raw)

        val llmCallsCategories =
            mapOf(
                "build_context" to contextResult.llmCalls,
                "response" to 1,
            )
        val promptTokensCategories =
            mapOf(
                "build_context" to contextResult.promptTokens,
                "response" to promptTokens,
            )
        val outputTokensCategories =
            mapOf(
                "build_context" to contextResult.outputTokens,
                "response" to outputTokens,
            )

        return QueryResult(
            answer = parsed.raw,
            context = contextResult.contextChunks,
            contextRecords = contextResult.contextRecords.toImmutableContextRecords(),
            contextText = contextResult.contextText,
            followUpQueries = parsed.followUps,
            score = parsed.score,
            llmCalls = llmCallsCategories.values.sum(),
            promptTokens = promptTokensCategories.values.sum(),
            outputTokens = outputTokensCategories.values.sum(),
            llmCallsCategories = llmCallsCategories,
            promptTokensCategories = promptTokensCategories,
            outputTokensCategories = outputTokensCategories,
        )
    }

    /**
     * Streams partial model-generated tokens for a question using the configured system prompt and context.
     *
     * Builds a token-budgeted context for the question, notifies callbacks of the context, constructs the final prompt
     * by injecting the context and response type, and then emits partial response segments as the streaming
     * model produces them.
     *
     * @param question The user question to answer.
     * @param responseType A label inserted into the system prompt that instructs the model how to format the response.
     * @return A Flow that emits partial response strings (tokens or token groups) as they arrive and closes
     * when the full response is complete or with an error if streaming fails.
     */
    fun streamAnswer(
        question: String,
        responseType: String,
    ): Flow<String> =
        callbackFlow {
            val contextResult =
                contextBuilder.buildContext(
                    query = question,
                    k = topK,
                    maxContextTokens = maxContextTokens,
                )
            callbacks.forEach { it.onContext(contextResult.contextRecords) }
            val prompt = buildPrompt(responseType, contextResult.contextText)
            var received = false
            streamingModel.chat(
                listOf(
                    SystemMessage(prompt),
                    UserMessage(question),
                ),
                object : StreamingChatResponseHandler {
                    override fun onPartialResponse(partialResponse: String) {
                        received = received || partialResponse.isNotEmpty()
                        callbacks.forEach { it.onLLMNewToken(partialResponse) }
                        trySend(partialResponse)
                    }

                    override fun onCompleteResponse(response: ChatResponse) {
                        if (!received) {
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
     * Build a token-budgeted set of context chunks relevant to the given question.
     *
     * @param question The user question used to retrieve relevant context.
     * @return A list of QueryContextChunk objects (id, text, score) selected for the question, limited by the
     * configured topK and maxContextTokens. */
    suspend fun buildContext(question: String): List<QueryContextChunk> =
        contextBuilder
            .buildContext(
                query = question,
                k = topK,
                maxContextTokens = maxContextTokens,
            ).contextChunks

    /**
     * Builds the final system prompt by substituting the `{context_data}` and `{response_type}` placeholders.
     *
     * @param responseType The response type to insert into the `{response_type}` placeholder.
     * @param context The context text to insert into the `{context_data}` placeholder.
     * @return The prompt string with the provided context and response type substituted into the template.
     */
    private fun buildPrompt(
        responseType: String,
        context: String,
    ): String =
        systemPrompt
            .renderQueryPrompt("context_data" to context, "response_type" to responseType)

    /**
     * Sends the prompt to the streaming chat model, accumulates streamed tokens, and returns the final
     * assembled response.
     *
     * The method sends `prompt` to the configured streaming model, collects partial tokens as they arrive, and
     * notifies any registered callbacks of new tokens. If the streaming model fails, a fallback string is
     * returned.
     *
     * @param prompt The prompt to send to the streaming chat model.
     * @return The complete response text assembled from streamed tokens, or the literal `"No response
     * generated."` if generation failed.
     */
    private suspend fun generate(
        systemPrompt: String,
        userMessage: String,
    ): String {
        val builder = StringBuilder()
        val future = CompletableFuture<String>()
        streamingModel.chat(
            listOf(
                SystemMessage(systemPrompt),
                UserMessage(userMessage),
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
        return future.await()
    }

    private val contextBuilder =
        BasicSearchContextBuilder(
            embeddingModel = embeddingModel,
            vectorStore = vectorStore,
            textUnits = textUnits,
            textEmbeddings = textEmbeddings,
            columnDelimiter = columnDelimiter,
            encoding = encoding,
        )
}

internal val DEFAULT_BASIC_SEARCH_SYSTEM_PROMPT =
    loadQueryPrompt("basic_search_system_prompt")
