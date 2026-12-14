package com.microsoft.graphrag.query

import com.microsoft.graphrag.cli.QueryCommand
import com.microsoft.graphrag.index.Claim
import com.microsoft.graphrag.index.CommunityReport
import com.microsoft.graphrag.index.Covariate
import com.microsoft.graphrag.index.Entity
import com.microsoft.graphrag.index.EntityEmbedding
import com.microsoft.graphrag.index.LocalVectorStore
import com.microsoft.graphrag.index.Payload
import com.microsoft.graphrag.index.Relationship
import com.microsoft.graphrag.index.TextEmbedding
import com.microsoft.graphrag.index.TextUnit
import dev.langchain4j.data.embedding.Embedding
import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler
import dev.langchain4j.model.embedding.EmbeddingModel
import dev.langchain4j.model.embedding.request.EmbeddingRequest
import dev.langchain4j.model.embedding.response.EmbeddingResponse
import dev.langchain4j.model.openai.OpenAiStreamingChatModel
import dev.langchain4j.model.output.Response
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Rule
import org.junit.rules.TemporaryFolder
import picocli.CommandLine
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class SearchWorkflowParityTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `basic keeps citation IDs and never drops streamed chunks`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            val embedder = mockk<EmbeddingModel>()
            every { embedder.embed(any<String>()) } returns Response.from(Embedding.from(floatArrayOf(0f, 1f)))
            every { chat.chat(any<List<ChatMessage>>(), any<StreamingChatResponseHandler>()) } answers {
                val prompt = firstArg<List<ChatMessage>>().first().toString()
                assertTrue("7|" in prompt)
                val handler = secondArg<StreamingChatResponseHandler>()
                repeat(200) { handler.onPartialResponse("a") }
                handler.onCompleteResponse(response("a".repeat(200)))
            }
            val unit = TextUnit("persistent-id", "chunk", "text | with delimiter", "doc", shortId = "7")
            val vectors = listOf(TextEmbedding("unusable", listOf(0.0)), TextEmbedding("chunk", listOf(0.0, 1.0)))
            val store = LocalVectorStore(temporaryFolder.root.toPath().resolve("vectors.json"), Payload(vectors, emptyList()))
            val callbacks = CollectingQueryCallbacks()
            val engine = BasicQueryEngine(chat, embedder, store, listOf(unit), vectors, callbacks = listOf(callbacks))
            val answer = withTimeout(5_000) { engine.streamAnswer("query", "paragraphs").toList().joinToString("") }
            assertEquals("a".repeat(200), answer)
            val source = callbacks.contextRecords.getValue("sources").single()
            assertEquals("7", source["id"])
            assertEquals("persistent-id", source["source_id"])
        }

    @Test
    fun `global uses the full report and ignores zero score points in both response paths`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            val calls = mutableListOf<String>()
            every { chat.chat(any<List<ChatMessage>>(), any<StreamingChatResponseHandler>()) } answers {
                val prompt = firstArg<List<ChatMessage>>().first().toString()
                calls += prompt
                val result =
                    if ("MAP" in prompt) {
                        """{"points":[{"description":"ignored evidence","score":0},{"description":"chosen evidence","score":81}]}"""
                    } else {
                        assertTrue("chosen evidence" in prompt)
                        assertFalse("ignored evidence" in prompt)
                        "final answer"
                    }
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(response(result))
            }
            val engine =
                GlobalSearchEngine(
                    chat,
                    listOf(CommunityReport(1, "summary", fullContent = "FULL REPORT", shortId = "short")),
                    mapSystemPrompt = "MAP {context_data}",
                    reduceSystemPrompt = "REDUCE {report_data}",
                )
            assertEquals("final answer", engine.search("query").answer)
            assertEquals("final answer", engine.streamSearch("query").toList().joinToString(""))
            assertEquals(4, calls.size)
            assertTrue("FULL REPORT" in calls[0] && "short|" in calls[0])
            assertEquals(calls[1], calls[3])
        }

    @Test
    fun `global stops after dynamics rejects all reports and counts rating repetitions`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            var requests = 0
            every { chat.chat(any<List<ChatMessage>>(), any<StreamingChatResponseHandler>()) } answers {
                requests++
                assertTrue("RATE" in firstArg<List<ChatMessage>>().first().toString())
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(response("""{"rating":0}"""))
            }
            val engine =
                GlobalSearchEngine(
                    chat,
                    listOf(CommunityReport(1, "report")),
                    dynamicCommunitySelection = true,
                    dynamicNumRepeats = 3,
                    ratingPrompt = "RATE {description}",
                )
            val result = engine.search("query")
            assertEquals(3, requests)
            assertEquals(3, result.llmCallsCategories["build_context"])
            assertTrue(result.mapResponses.isEmpty())
            assertEquals("false", result.contextRecords.getValue("reports").single()["in_context"])
        }

    @Test
    fun `drift fans out within depth and streams only the final answer`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            val local = mockk<LocalQueryEngine>()
            val embedder = mockk<EmbeddingModel>()
            every { embedder.embed("hypothetical expansion") } returns Response.from(Embedding.from(floatArrayOf(1f, 0f)))
            coEvery { local.answer(any(), any(), any(), any(), any()) } answers {
                QueryResult("local ${firstArg<String>()}", emptyList(), followUpQueries = listOf("next generation"))
            }
            val prompts = mutableListOf<String>()
            every { chat.chat(any<String>(), any<StreamingChatResponseHandler>()) } answers {
                val prompt = firstArg<String>()
                val result =
                    if ("hypothetical answer" in prompt) {
                        "hypothetical expansion"
                    } else {
                        prompts += prompt
                        val followUp = if ("FIRST REPORT" in prompt) "first action" else "second action"
                        """{"intermediate_answer":"primer draft","score":90,"follow_up_queries":["$followUp"]}"""
                    }
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(response(result))
            }
            every { chat.chat(any<List<ChatMessage>>(), any<StreamingChatResponseHandler>()) } answers {
                val handler = secondArg<StreamingChatResponseHandler>()
                handler.onPartialResponse("final")
                handler.onCompleteResponse(response("final"))
            }
            val callbacks = CollectingQueryCallbacks()
            val engine =
                DriftSearchEngine(
                    streamingModel = chat,
                    communityReports = listOf(CommunityReport(1, "FIRST REPORT"), CommunityReport(2, "SECOND REPORT")),
                    localQueryEngine = local,
                    maxIterations = 1,
                    primerFolds = 2,
                    reportEmbeddings = mapOf(1 to listOf(1.0, 0.0), 2 to listOf(0.0, 1.0)),
                    embeddingModel = embedder,
                    callbacks = listOf(callbacks),
                )
            val answer = engine.streamSearch("query").toList().joinToString("")
            assertEquals("final", answer)
            assertEquals(2, prompts.size)
            assertTrue(prompts.all { ("FIRST REPORT" in it) xor ("SECOND REPORT" in it) })
            coVerify(exactly = 2) { local.answer(any(), any(), any(), any(), any()) }
            val graph = checkNotNull(callbacks.driftGraph)
            assertEquals(4, graph.nodes.size)
            assertEquals(4, graph.edges.size)
            assertEquals(1, graph.nodes.count { it.answer == null })
            assertTrue(graph.toJson().contains("context_data"))
            assertTrue(graph.edges.all { it.weight == 1.0 })
        }

    @Test
    fun `local uses entity community IDs and emits shared source once`() =
        runBlocking {
            val embedder = mockk<EmbeddingModel>()
            every { embedder.embed(any<String>()) } returns Response.from(Embedding.from(floatArrayOf(1f, 0f)))
            val entities =
                listOf(
                    Entity("a", "Alice", "PERSON", "", communityIds = listOf(2), textUnitIds = listOf("unit")),
                    Entity("b", "Bob", "PERSON", "", communityIds = listOf(2), textUnitIds = listOf("unit")),
                )
            val vectors = listOf(EntityEmbedding("a", listOf(1.0, 0.0)), EntityEmbedding("b", listOf(0.9, 0.1)))
            val store = LocalVectorStore(temporaryFolder.root.toPath().resolve("vectors.json"), Payload(emptyList(), vectors))
            val builder =
                LocalSearchContextBuilder(
                    embeddingModel = embedder,
                    vectorStore = store,
                    textUnits = listOf(TextUnit("unit", "chunk", "both people", "doc", shortId = "12")),
                    textEmbeddings = emptyList(),
                    entities = entities,
                    entitySummaries = emptyList(),
                    relationships = listOf(Relationship("a", "b", "KNOWS", sourceChunkId = "chunk")),
                    claims = emptyList(),
                    covariates = emptyMap(),
                    communities = emptyList(),
                    communityReports = listOf(CommunityReport(2, "summary", fullContent = "FULL LOCAL REPORT")),
                )
            val context = builder.buildContext("question")
            assertEquals("12", context.contextRecords.getValue("sources").single()["id"])
            assertEquals(listOf("unit"), context.contextChunks.map { it.id })
            assertTrue("FULL LOCAL REPORT" in context.contextText)
            assertTrue("|Alice|Bob|KNOWS|" in context.contextText)
        }

    @Test
    fun `local restores the last fitting prefix and tags rejected covariates`() =
        runBlocking {
            val embedder = mockk<EmbeddingModel>()
            every { embedder.embed(any<String>()) } returns Response.from(Embedding.from(floatArrayOf(1f, 0f)))
            val entities = listOf(Entity("a", "Alice", "PERSON", ""), Entity("b", "Bob", "PERSON", ""))
            val vectors = listOf(EntityEmbedding("a", listOf(1.0, 0.0)), EntityEmbedding("b", listOf(0.9, 0.1)))
            val store = LocalVectorStore(temporaryFolder.root.toPath().resolve("vectors.json"), Payload(emptyList(), vectors))
            val builder =
                LocalSearchContextBuilder(
                    embeddingModel = embedder,
                    vectorStore = store,
                    textUnits = emptyList(),
                    textEmbeddings = emptyList(),
                    entities = entities,
                    entitySummaries = emptyList(),
                    relationships = listOf(Relationship("a", "b", "KNOWS", sourceChunkId = "", description = "works together")),
                    claims = emptyList(),
                    covariates =
                        mapOf(
                            "claim" to
                                listOf(
                                    Covariate("first", "a", "claim", mapOf("description" to "first fact")),
                                    Covariate("second", "b", "claim", mapOf("description" to "more detail ".repeat(40))),
                                ),
                        ),
                    communities = emptyList(),
                    communityReports = emptyList(),
                )
            val full = builder.buildContext("question", textUnitProp = 0.0, communityProp = 0.0)
            val limit = full.promptTokens - 5
            val bounded =
                builder.buildContext(
                    "question",
                    textUnitProp = 0.0,
                    communityProp = 0.0,
                    maxContextTokens = limit,
                    returnCandidateContext = true,
                )
            assertTrue(bounded.promptTokens <= limit)
            val included = bounded.contextRecords.getValue("claim").associate { it["id"] to it["in_context"] }
            assertEquals(mapOf<String?, String?>("first" to "true", "second" to "false"), included)
            assertTrue("works together" in bounded.contextText)
        }

    @Test
    fun `basic presents vector matches in index order`() =
        runBlocking {
            val embedder = mockk<EmbeddingModel>()
            every { embedder.embed(any<String>()) } returns Response.from(Embedding.from(floatArrayOf(1f, 0f)))
            val units = listOf(TextUnit("first", "first", "first text", "doc"), TextUnit("best", "best", "best text", "doc"))
            val vectors = listOf(TextEmbedding("first", listOf(0.5, 0.5)), TextEmbedding("best", listOf(1.0, 0.0)))
            val store = LocalVectorStore(temporaryFolder.root.toPath().resolve("basic-ranking.json"), Payload(vectors, emptyList()))
            val builder = BasicSearchContextBuilder(embedder, store, units, vectors)
            assertEquals(listOf("best"), builder.buildContext("query", k = 1).contextChunks.map { it.id })
            assertEquals(listOf("first", "best"), builder.buildContext("query", k = 2).contextChunks.map { it.id })
        }

    @Test
    fun `local ranks entities by retrieval and external links by distinct neighbors`() =
        runBlocking {
            val embedder = mockk<EmbeddingModel>()
            every { embedder.embed(any<String>()) } returns Response.from(Embedding.from(floatArrayOf(1f, 0f)))
            val entities =
                listOf(
                    Entity("a", "A", "PERSON", "", rank = 1.0, textUnitIds = listOf("other", "first")),
                    Entity("b", "B", "PERSON", "", rank = 20.0, textUnitIds = listOf("other", "first")),
                )
            val vectors = listOf(EntityEmbedding("a", listOf(1.0, 0.0)), EntityEmbedding("b", listOf(0.5, 0.5)))
            val store = LocalVectorStore(temporaryFolder.root.toPath().resolve("local-ranking.json"), Payload(emptyList(), vectors))
            val builder =
                LocalSearchContextBuilder(
                    embeddingModel = embedder,
                    vectorStore = store,
                    textUnits =
                        listOf(
                            TextUnit("other", "other", "other source", "doc", relationshipIds = listOf("by", "bz")),
                            TextUnit("first", "first", "first source", "doc", relationshipIds = listOf("ay")),
                        ),
                    textEmbeddings = emptyList(),
                    entities = entities,
                    entitySummaries = emptyList(),
                    relationships =
                        listOf(
                            Relationship("a", "x", "LINK", sourceChunkId = "", rank = 10.0, id = "ax"),
                            Relationship("x", "a", "LINK", sourceChunkId = "", rank = 10.0, id = "xa"),
                            Relationship("a", "y", "LINK", sourceChunkId = "", rank = 1.0, id = "ay"),
                            Relationship("b", "y", "LINK", sourceChunkId = "", rank = 2.0, id = "by"),
                            Relationship("b", "z", "LINK", sourceChunkId = "", rank = 10.0, id = "bz"),
                        ),
                    claims = emptyList(),
                    covariates = emptyMap(),
                    communities = emptyList(),
                    communityReports = emptyList(),
                )
            val context = builder.buildContext("query", topKRelationships = 1)
            assertEquals(listOf("A", "B"), context.contextRecords.getValue("entities").map { it["entity"] })
            assertEquals(listOf("by", "ay"), context.contextRecords.getValue("relationships").map { it["id"] })
            assertEquals(listOf("first", "other"), context.contextChunks.map { it.id })
        }

    @Test
    fun `global ranks reports by occurrence and reduces a prefix of scored evidence`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            every { chat.chat(any<List<ChatMessage>>(), any<StreamingChatResponseHandler>()) } answers {
                val prompt = firstArg<List<ChatMessage>>().first().toString()
                val result =
                    if ("MAP" in prompt) {
                        assertTrue(prompt.indexOf("COMMON REPORT") in 0 until prompt.indexOf("RARE REPORT"))
                        assertFalse("UNRANKED REPORT" in prompt)
                        val longEvidence = "oversized ".repeat(120)
                        """{"points":[{"description":"low evidence","score":1},{"description":"$longEvidence","score":90},{"description":"high evidence","score":100}]}"""
                    } else {
                        assertTrue("high evidence" in prompt)
                        assertFalse("oversized" in prompt)
                        assertFalse("low evidence" in prompt)
                        "final"
                    }
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(response(result))
            }
            val engine =
                GlobalSearchEngine(
                    chat,
                    listOf(
                        CommunityReport(1, "RARE REPORT", rank = 9.0),
                        CommunityReport(2, "COMMON REPORT", rank = 1.0),
                        CommunityReport(3, "UNRANKED REPORT", rank = null),
                    ),
                    mapSystemPrompt = "MAP {context_data}",
                    reduceSystemPrompt = "REDUCE {report_data}",
                    maxDataTokens = 48,
                    communityWeights = mapOf(1 to 1, 2 to 5, 3 to 9),
                    shuffleReports = false,
                )
            assertEquals("final", engine.search("query").answer)
        }

    @Test
    fun `global preserves Python seeded report order for tied scores`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            every { chat.chat(any<List<ChatMessage>>(), any<StreamingChatResponseHandler>()) } answers {
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(response("""{"points":[]}"""))
            }
            val reports = List(10) { CommunityReport(it, "Report $it") }
            val engine = GlobalSearchEngine(chat, reports)
            val result = engine.search("query")
            assertEquals(
                listOf("4", "1", "3", "2", "6", "9", "7", "5", "8", "0"),
                result.contextRecords.getValue("reports").map { it["id"] },
            )
        }

    @Test
    fun `drift executes the highest scored pending action first`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            val local = mockk<LocalQueryEngine>()
            every { chat.chat(any<String>(), any<StreamingChatResponseHandler>()) } answers {
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(
                    response("""{"intermediate_answer":"primer","score":1,"follow_up_queries":["low","high"]}"""),
                )
            }
            coEvery { local.answer(any(), any(), any(), any(), any()) } returns QueryResult("answer", emptyList(), score = 3.0)
            val engine =
                DriftSearchEngine(
                    streamingModel = chat,
                    communityReports = listOf(CommunityReport(1, "report")),
                    localQueryEngine = local,
                    maxIterations = 1,
                    primerReportLimit = 1,
                    actionScorer = { if (it == "high") 2.0 else 1.0 },
                )
            val graph = engine.search("query", reduce = false).graph
            coVerify(exactly = 1) { local.answer("high", any(), any(), "query", 1) }
            coVerify(exactly = 0) { local.answer("low", any(), any(), any(), any()) }
            assertEquals(1.0, graph.nodes.single { it.query == "low" }.score)
            assertEquals(3.0, graph.nodes.single { it.query == "high" }.score)
        }

    @Test
    fun `local uses recent user turns for retrieval and chronological QA for context`() =
        runBlocking {
            val embedder = mockk<EmbeddingModel>()
            every { embedder.embed("query\nrecent question\nold question | detail") } returns
                Response.from(Embedding.from(floatArrayOf(1f, 0f)))
            val vectors = listOf(EntityEmbedding("entity", listOf(1.0, 0.0)))
            val store = LocalVectorStore(temporaryFolder.root.toPath().resolve("history.json"), Payload(emptyList(), vectors))
            val builder =
                LocalSearchContextBuilder(
                    embeddingModel = embedder,
                    vectorStore = store,
                    textUnits = listOf(TextUnit("unit", "unit", "source", "doc", attributes = mapOf("chapter" to "three"))),
                    textEmbeddings = emptyList(),
                    entities = listOf(Entity("entity", "Entity", "PERSON", "", textUnitIds = listOf("unit"))),
                    entitySummaries = emptyList(),
                    relationships = emptyList(),
                    claims = listOf(Claim("Entity", "Object", "TYPE", "TRUE", "", "", "legacy copy", "")),
                    covariates =
                        mapOf(
                            "claim" to listOf(Covariate("claim-id", "entity", "claim", mapOf("status" to "TRUE"), shortId = "4")),
                        ),
                    communities = emptyList(),
                    communityReports = emptyList(),
                )
            val history =
                LocalSearchContextBuilder.ConversationHistory(
                    listOf(
                        LocalSearchContextBuilder.ConversationTurn(
                            LocalSearchContextBuilder.ConversationTurn.Role.USER,
                            "old question | detail",
                        ),
                        LocalSearchContextBuilder.ConversationTurn(
                            LocalSearchContextBuilder.ConversationTurn.Role.ASSISTANT,
                            "assistant reply",
                        ),
                        LocalSearchContextBuilder.ConversationTurn(
                            LocalSearchContextBuilder.ConversationTurn.Role.USER,
                            "recent question",
                        ),
                    ),
                )
            val result = builder.buildContext("query", conversationHistory = history, conversationHistoryUserTurnsOnly = false)
            assertEquals(
                listOf("old question | detail", "assistant reply", "recent question"),
                result.contextRecords.getValue("conversation history").map { it["content"] },
            )
            assertTrue(result.contextText.contains("user|\"old question | detail\""))
            assertEquals("three", result.contextRecords.getValue("sources").single()["chapter"])
            assertEquals("4", result.contextRecords.getValue("claim").single()["id"])
            assertTrue("legacy copy" in result.contextText)
            assertEquals(listOf("unit"), result.contextChunks.map { it.id })
        }

    @Test
    fun `global attaches bounded conversation to every map batch only`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            every { chat.chat(any<List<ChatMessage>>(), any<StreamingChatResponseHandler>()) } answers {
                val prompt = firstArg<List<ChatMessage>>().first().toString()
                val output =
                    if ("MAP" in prompt) {
                        assertTrue("-----Conversation History-----" in prompt)
                        assertTrue("previous | topic" in prompt)
                        assertFalse("excluded turn" in prompt)
                        """{"points":[{"description":"evidence","score":90}]}"""
                    } else {
                        assertTrue("evidence" in prompt)
                        assertFalse("previous | topic" in prompt)
                        "final"
                    }
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(response(output))
            }
            val engine =
                GlobalSearchEngine(
                    chat,
                    List(3) { CommunityReport(it, "report ".repeat(25), attributes = mapOf("custom" to "column value")) },
                    maxContextTokens = 82,
                    conversationHistoryMaxTurns = 1,
                    mapSystemPrompt = "MAP {context_data}",
                    reduceSystemPrompt = "REDUCE {report_data}",
                )
            val result = engine.search("query", conversationHistory = listOf("previous | topic", "excluded turn"))
            assertEquals("final", result.answer)
            assertEquals(3, result.mapResponses.size)
            assertEquals("previous | topic", result.contextRecords.getValue("conversation history").single()["content"])
            assertEquals("column value", result.contextRecords.getValue("reports").first()["custom"])
        }

    @Test
    fun `drift puts the extra report in the first primer fold`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            val prompts = java.util.concurrent.ConcurrentLinkedQueue<String>()
            every { chat.chat(any<String>(), any<StreamingChatResponseHandler>()) } answers {
                prompts += firstArg<String>()
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(
                    response("""{"intermediate_answer":"primer","score":1,"follow_up_queries":["follow up"]}"""),
                )
            }
            val engine =
                DriftSearchEngine(
                    streamingModel = chat,
                    communityReports = List(3) { CommunityReport(it, "SUMMARY $it", fullContent = "FULL REPORT $it") },
                    localQueryEngine = mockk(),
                    primerSystemPrompt = "{community_reports}",
                    primerFolds = 2,
                    maxIterations = 0,
                )
            engine.search("query", reduce = false)
            assertEquals(2, prompts.size)
            assertTrue(prompts.any { it.startsWith("FULL REPORT 0\n\nFULL REPORT 1") })
            assertTrue(prompts.any { it.startsWith("FULL REPORT 2") })
            assertTrue(prompts.none { "SUMMARY" in it })
        }

    @Test
    fun `local sends the same DRIFT action prompt for complete and streamed answers`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            val embedder = mockk<EmbeddingModel>()
            every { embedder.embed("action query") } returns Response.from(Embedding.from(floatArrayOf(1f, 0f)))
            val calls = mutableListOf<List<ChatMessage>>()
            every { chat.chat(any<List<ChatMessage>>(), any<StreamingChatResponseHandler>()) } answers {
                calls += firstArg<List<ChatMessage>>()
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(response("answer"))
            }
            val vectors = listOf(EntityEmbedding("entity", listOf(1.0, 0.0)))
            val store = LocalVectorStore(temporaryFolder.root.toPath().resolve("prompt.json"), Payload(emptyList(), vectors))
            val engine =
                LocalQueryEngine(
                    streamingModel = chat,
                    embeddingModel = embedder,
                    vectorStore = store,
                    textUnits = listOf(TextUnit("unit", "unit", "literal {response_type}", "doc")),
                    textEmbeddings = emptyList(),
                    entities = listOf(Entity("entity", "Entity", "PERSON", "", textUnitIds = listOf("unit"))),
                    entitySummaries = emptyList(),
                    relationships = emptyList(),
                    claims = emptyList(),
                    covariates = emptyMap(),
                    communities = emptyList(),
                    communityReports = emptyList(),
                    systemPrompt = "Actions: {followups} | Overall: {global_query} | Format: {response_type}\n{context_data}",
                )
            val answer = engine.answer("action query", "Markdown", driftQuery = "overall {followups}", driftFollowups = 7)
            val stream = engine.streamAnswer("action query", "Markdown", driftQuery = "overall {followups}", driftFollowups = 7).toList()
            assertEquals("answer", answer.answer)
            assertEquals("answer", stream.joinToString(""))
            assertEquals(2, calls.size)
            assertEquals(calls[0], calls[1])
            val prompt = (calls[0][0] as SystemMessage).text()
            assertTrue(prompt.startsWith("Actions: 7 | Overall: overall {followups} | Format: Markdown\n"))
            assertTrue("literal {response_type}" in prompt)
            assertEquals("action query", (calls[0][1] as UserMessage).singleText())
        }

    @Test
    fun `cli accepts Python positional queries and preserves the legacy option`() {
        val raw = "  東京について\n教えてください  "
        val positional = QueryCommand()
        CommandLine(positional).parseArgs(raw)
        assertEquals(raw, positional.inputQuery())
        assertEquals("global", positional.method)

        val named = QueryCommand()
        CommandLine(named).parseArgs("-q", raw, "-m", "local")
        assertEquals(raw, named.inputQuery())
        assertEquals("local", named.method)

        val conflicting = QueryCommand()
        CommandLine(conflicting).parseArgs(raw, "--query", "other")
        assertFailsWith<CommandLine.ParameterException> { conflicting.inputQuery() }
        assertFailsWith<CommandLine.ParameterException> { QueryCommand().inputQuery() }
    }

    @Test
    fun `basic and local embed whitespace queries verbatim and handle empty queries separately`() =
        runBlocking {
            val embedder = mockk<EmbeddingModel>()
            every { embedder.embed(any<EmbeddingRequest>()) } answers {
                assertEquals(" \t ", firstArg<EmbeddingRequest>().inputs().single().text())
                EmbeddingResponse.builder().embeddings(listOf(Embedding.from(floatArrayOf(1f, 0f)))).build()
            }
            val units = listOf(TextUnit("unit", "unit", "source", "doc"))
            val textVectors = listOf(TextEmbedding("unit", listOf(1.0, 0.0)))
            val entities = listOf(Entity("a", "Entity", "PERSON", "", textUnitIds = listOf("unit")))
            val entityVectors = listOf(EntityEmbedding("a", listOf(1.0, 0.0)))
            val store = LocalVectorStore(temporaryFolder.root.toPath().resolve("whitespace.json"), Payload(textVectors, entityVectors))
            val basic = BasicSearchContextBuilder(embedder, store, units, textVectors)
            val local =
                LocalSearchContextBuilder(
                    embeddingModel = embedder,
                    vectorStore = store,
                    textUnits = units,
                    textEmbeddings = textVectors,
                    entities = entities,
                    entitySummaries = emptyList(),
                    relationships = emptyList(),
                    claims = emptyList(),
                    covariates = emptyMap(),
                    communities = emptyList(),
                    communityReports = emptyList(),
                )
            assertTrue(basic.buildContext("").contextChunks.isEmpty())
            assertEquals(
                "unit",
                local
                    .buildContext("")
                    .contextChunks
                    .single()
                    .id,
            )
            assertEquals(
                "unit",
                basic
                    .buildContext(" \t ")
                    .contextChunks
                    .single()
                    .id,
            )
            assertEquals(
                "unit",
                local
                    .buildContext(" \t ")
                    .contextChunks
                    .single()
                    .id,
            )
            verify(exactly = 2) { embedder.embed(any<EmbeddingRequest>()) }
            verify(exactly = 0) { embedder.embed("") }
        }

    @Test
    fun `drift uses expansion only for retrieval and preserves exact follow-up queries`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            val local = mockk<LocalQueryEngine>()
            val embedder = mockk<EmbeddingModel>()
            val original = "  原質問  "
            val expansion = "  hypothetical text  "
            every { embedder.embed(expansion) } returns Response.from(Embedding.from(floatArrayOf(1f, 0f)))
            every { chat.chat(any<String>(), any<StreamingChatResponseHandler>()) } answers {
                val prompt = firstArg<String>()
                assertTrue(original in prompt)
                val output =
                    if ("hypothetical answer" in prompt) {
                        assertTrue("report body" in prompt)
                        expansion
                    } else {
                        assertFalse(expansion in prompt)
                        assertTrue("report body" in prompt)
                        """{"intermediate_answer":"primer","score":1,"follow_up_queries":["Case","case"," Case ","Case"]}"""
                    }
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(response(output))
            }
            coEvery { local.answer(any(), any(), any(), original, 4) } returns QueryResult("answer", emptyList())
            every { chat.chat(any<List<ChatMessage>>(), any<StreamingChatResponseHandler>()) } answers {
                assertEquals(original, (firstArg<List<ChatMessage>>()[1] as UserMessage).singleText())
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(response("final"))
            }
            var searched = false
            val engine =
                DriftSearchEngine(
                    streamingModel = chat,
                    communityReports = listOf(CommunityReport(1, "summary", id = "report", fullContent = "report body")),
                    localQueryEngine = local,
                    embeddingModel = embedder,
                    maxIterations = 1,
                    primerReportLimit = 4,
                    reportVectorSearch = { vector, limit, allowed ->
                        assertEquals(listOf(1.0, 0.0), vector)
                        assertEquals(4, limit)
                        assertEquals(setOf("report"), allowed)
                        searched = true
                        listOf("report" to 1.0)
                    },
                )
            val result = engine.search(original)
            assertTrue(searched)
            assertEquals("final", result.answer)
            assertEquals(listOf(original, "Case", "case", " Case "), result.graph.nodes.map { it.query })
            for (followUp in listOf("Case", "case", " Case ")) {
                coVerify(exactly = 1) { local.answer(followUp, any(), any(), original, 4) }
            }
            verify(exactly = 1) { embedder.embed(expansion) }
            verify(exactly = 0) { embedder.embed(original) }
        }

    @Test
    fun `drift falls back to the original input only for empty expansion`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            val embedder = mockk<EmbeddingModel>()
            every { embedder.embed("original") } returns Response.from(Embedding.from(floatArrayOf(1f, 0f)))
            every { chat.chat(any<String>(), any<StreamingChatResponseHandler>()) } answers {
                val output =
                    if ("hypothetical answer" in firstArg<String>()) {
                        ""
                    } else {
                        """{"intermediate_answer":"primer","score":1,"follow_up_queries":["follow up"]}"""
                    }
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(response(output))
            }
            val engine =
                DriftSearchEngine(
                    streamingModel = chat,
                    communityReports = listOf(CommunityReport(1, "has vector"), CommunityReport(2, "no vector")),
                    localQueryEngine = mockk(),
                    reportEmbeddings = mapOf(1 to listOf(1.0, 0.0)),
                    embeddingModel = embedder,
                    maxIterations = 0,
                )
            val result = engine.search("original", reduce = false)
            val reports = result.contextRecords.getValue("reports").associate { it.getValue("community_id") to it.getValue("in_context") }
            assertEquals(mapOf("1" to "true", "2" to "false"), reports)
            verify(exactly = 1) { embedder.embed("original") }
        }

    @Test
    fun `drift rejects missing input and missing generated follow-ups`() =
        runBlocking {
            val chat = mockk<OpenAiStreamingChatModel>()
            val local = mockk<LocalQueryEngine>()
            every { chat.chat(any<String>(), any<StreamingChatResponseHandler>()) } answers {
                secondArg<StreamingChatResponseHandler>().onCompleteResponse(
                    response("""{"intermediate_answer":"primer","score":1,"follow_up_queries":[]}"""),
                )
            }
            val engine =
                DriftSearchEngine(
                    streamingModel = chat,
                    communityReports = listOf(CommunityReport(1, "report")),
                    localQueryEngine = local,
                )
            assertFailsWith<IllegalArgumentException> { engine.search("") }
            assertFailsWith<IllegalStateException> { engine.search("question") }
            verify(exactly = 1) { chat.chat(any<String>(), any<StreamingChatResponseHandler>()) }
            coVerify(exactly = 0) { local.answer(any(), any(), any(), any(), any()) }
        }

    @Test
    fun `query resolves legacy output and both forms of dotenv references`() {
        val root = temporaryFolder.root.toPath()
        Files.writeString(root.resolve(".env"), "ARTIFACT_DIR=\"nested/#artifacts\" # local\nPLAIN=value # local")
        val env = QueryEnvironment(root) { null }
        assertEquals("nested/#artifacts/value", env.expand("\$ARTIFACT_DIR/\${PLAIN}"))
        val settings = root.resolve("settings.yaml")
        Files.writeString(settings, "basic_search: {k: 2}")
        assertEquals(
            root.resolve("sample-index/output"),
            QueryConfigLoader
                .load(root, null)
                .indexes
                .single()
                .path,
        )
        Files.writeString(settings, "output_storage: {base_dir: '\$ARTIFACT_DIR'}")
        assertEquals(
            root.resolve("nested/#artifacts"),
            QueryConfigLoader
                .load(root, null)
                .indexes
                .single()
                .path,
        )
    }

    @Test
    fun `reads Python concurrent and drift action settings`() {
        val root = temporaryFolder.root.toPath()
        Files.writeString(
            root.resolve("settings.yaml"),
            """
            concurrent_requests: 4
            drift_search:
              primer_folds: 3
              concurrency: 2
              n_depth: 4
              drift_k_followups: 7
              data_max_tokens: 3500
              local_search_top_k_mapped_entities: 8
              local_search_text_unit_prop: 0.75
              local_search_community_prop: 0.15
            """.trimIndent(),
        )
        val settings = QueryConfigLoader.load(root, null)
        assertEquals(4, settings.concurrentRequests)
        assertEquals(3, settings.drift.primerFolds)
        assertEquals(7, settings.drift.primerReportLimit)
        assertEquals(3500, settings.drift.dataMaxTokens)
        assertEquals(8, settings.drift.localOptions.topKEntities)
        assertEquals(0.75, settings.drift.localOptions.textUnitProp)
    }

    private fun response(text: String): ChatResponse = ChatResponse.builder().aiMessage(AiMessage(text)).build()
}
