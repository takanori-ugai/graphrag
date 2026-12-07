package com.microsoft.graphrag.index

import com.microsoft.graphrag.cli.GraphRagCli
import com.microsoft.graphrag.query.QueryIndexLoader
import com.sun.net.httpserver.HttpServer
import kotlinx.serialization.json.JsonPrimitive
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.io.LocalInputFile
import org.junit.Rule
import org.junit.rules.TemporaryFolder
import picocli.CommandLine
import java.net.InetSocketAddress
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

class IndexWorkflowTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `fast update merges new documents and only publishes successful generations`() {
        val root = temporaryFolder.root.toPath()
        val failReports = AtomicBoolean()
        val calls = AtomicInteger()
        withServer { server ->
            server.createContext("/v1/chat/completions") { exchange ->
                exchange.use {
                    calls.incrementAndGet()
                    val body = it.requestBody.bufferedReader().readText()
                    check("Return only valid JSON" !in body && "-Real Data-" !in body) { "Fast indexing called LLM graph extraction." }
                    val response =
                        if (failReports.get()) {
                            """{"error":{"message":"fixture failure"}}"""
                        } else {
                            chatResponse(
                                "Grounded report.",
                            )
                        }
                    it.responseHeaders.set("Content-Type", "application/json")
                    it.sendResponseHeaders(if (failReports.get()) 400 else 200, response.toByteArray().size.toLong())
                    it.responseBody.write(response.toByteArray())
                }
            }
            settings(root, server.address.port)
            val input = Files.createDirectory(root.resolve("input"))
            Files.writeString(input.resolve("old.txt"), "Alice meets Bob in New York.")
            val output = root.resolve("output")
            assertEquals(0, execute(root, "index", "fast"))
            val initial = QueryIndexLoader(output).load()
            val alice = initial.entities.single { it.name == "ALICE" }
            val oldUnit = initial.textUnits.single().id
            assertTrue(initial.relationships.any { it.sourceId == alice.id && it.targetId == "BOB" })

            // A delta directory need only contain new documents; the old text unit stays indexed.
            Files.delete(input.resolve("old.txt"))
            Files.writeString(input.resolve("new.txt"), "Alice meets Carol in New York.")
            assertEquals(0, execute(root, "update", "fast-update"))
            val version = activeIndexDirectory(output)
            assertNotEquals(output, version)
            val updated = QueryIndexLoader(output).load()
            assertEquals(2, updated.textUnits.size)
            assertTrue(updated.textUnits.any { it.id == oldUnit })
            assertEquals(alice.id, updated.entities.single { it.name == "ALICE" }.id)
            assertTrue(updated.relationships.any { it.sourceId == alice.id && it.targetId == "CAROL" })

            val completedCalls = calls.get()
            assertEquals(0, execute(root, "update", "fast-update"))
            assertEquals(version, activeIndexDirectory(output))
            assertEquals(completedCalls, calls.get())

            Files.writeString(input.resolve("failure.txt"), "Alice meets David in New York.")
            failReports.set(true)
            assertNotEquals(0, execute(root, "update", "fast-update"))
            assertEquals(version, activeIndexDirectory(output))
            assertEquals(2, QueryIndexLoader(output).load().textUnits.size)
        }
    }

    @Test
    fun `standard update extracts and embeds only new document text`() {
        val root = temporaryFolder.root.toPath()
        val graphRequests = AtomicInteger()
        val vectorRequests = AtomicInteger()
        withServer { server ->
            server.createContext("/v1/chat/completions") { exchange ->
                exchange.use {
                    val body = it.requestBody.bufferedReader().readText()
                    val answer =
                        if ("-Real Data-" in body) {
                            graphRequests.incrementAndGet()
                            val target = if ("delta marker" in body) "CAROL" else "BOB"
                            """{"entities":[{"name":"ALICE","type":"PERSON","description":"A researcher."},{"name":"$target","type":"PERSON","description":"A collaborator."}],"relationships":[{"source":"ALICE","target":"$target","strength":1}]}"""
                        } else {
                            """{"title":"Research group","summary":"Grounded description.","rating":6.5,"rating_explanation":"Shared research.","findings":[{"summary":"Collaboration","explanation":"Alice collaborates."}]}"""
                        }
                    val response = chatResponse(answer).toByteArray()
                    it.responseHeaders.set("Content-Type", "application/json")
                    it.sendResponseHeaders(200, response.size.toLong())
                    it.responseBody.write(response)
                }
            }
            server.createContext("/v1/embeddings") { exchange ->
                exchange.use {
                    vectorRequests.incrementAndGet()
                    val response =
                        """{"data":[{"index":0,"embedding":[0.25,0.5]}],"usage":{"prompt_tokens":1,"total_tokens":1}}"""
                            .toByteArray()
                    it.responseHeaders.set("Content-Type", "application/json")
                    it.sendResponseHeaders(200, response.size.toLong())
                    it.responseBody.write(response)
                }
            }
            settings(root, server.address.port)
            val config = root.resolve("settings.yaml")
            Files.writeString(
                config,
                Files.readString(config).replace("names: []", "names: [text_unit_text]") +
                    """

                    embedding_models:
                      default_embedding_model:
                        model_provider: openai
                        model: vectors
                        api_base: http://127.0.0.1:${server.address.port}/v1
                        api_key: fixture
                    """.trimIndent().let {
                        "\n$it"
                    },
            )
            val input = Files.createDirectory(root.resolve("input"))
            Files.writeString(input.resolve("original.txt"), "Alice and Bob work together.")
            val output = root.resolve("output")
            assertEquals(0, execute(root, "index", "standard"))
            val original = QueryIndexLoader(output).load()
            val oldUnit = original.textUnits.single()
            assertEquals(1, graphRequests.get())
            assertEquals(1, vectorRequests.get())

            Files.writeString(input.resolve("added.txt"), "Alice and Carol work together, delta marker.")
            assertEquals(0, execute(root, "update", "standard-update"))
            val merged = QueryIndexLoader(output).load()
            assertEquals(2, graphRequests.get())
            assertEquals(2, vectorRequests.get())
            assertEquals(setOf("ALICE", "BOB", "CAROL"), merged.entities.map { it.name }.toSet())
            assertEquals(2.0, merged.entities.single { it.name == "ALICE" }.rank)
            assertTrue(merged.relationships.all { it.rank == 3.0 && it.id != null })
            assertTrue(merged.communityReports.any { it.title == "Research group" && it.rank == 6.5 })
            val generation = activeIndexDirectory(output)
            assertColumns(generation, "entities", "title", "human_readable_id", "degree", "frequency", "text_unit_ids")
            assertColumns(generation, "relationships", "source", "target", "combined_degree", "text_unit_ids")
            assertColumns(generation, "text_units", "document_id", "n_tokens", "entity_ids", "relationship_ids", "covariate_ids")
            assertColumns(generation, "documents", "id", "title", "text", "text_unit_ids")
            assertColumns(generation, "communities", "community", "parent", "children", "level", "entity_ids", "text_unit_ids")
            assertColumns(generation, "community_reports", "full_content", "rank", "findings", "full_content_json")
            assertColumns(generation, "embeddings.text_unit_text", "id", "embedding")
            assertTrue(Files.readString(generation.resolve("graph.graphml")).contains("ALICE"))
            assertEquals(2, merged.relationships.size)
            assertEquals(2, merged.textEmbeddings.size)
            assertTrue(merged.textEmbeddings.all { it.vector == listOf(0.25, 0.5) })
            assertEquals(original.textEmbeddings.single(), merged.textEmbeddings.first { it.chunkId == oldUnit.chunkId })
            assertEquals(
                2,
                merged.entities
                    .single { it.name == "ALICE" }
                    .textUnitIds.size,
            )
        }
    }

    @Test
    fun `prompt tune writes the three templates and indexing loads them`() {
        val root = temporaryFolder.root.toPath()
        withServer { server ->
            server.createContext("/v1/chat/completions") { exchange ->
                exchange.use {
                    val body = it.requestBody.bufferedReader().readText()
                    val content =
                        if ("Design indexing guidance" in body) {
                            """{"domain":"Transport","language":"English","persona":"Rail analyst","reporterRole":"Reporter","ratingGuidance":"Use service impact.","entityTypes":["STATION"]}"""
                        } else {
                            """{"entities":[{"name":"CENTRAL","type":"STATION","description":"A rail station."}],"relationships":[]}"""
                        }
                    val response = chatResponse(content).toByteArray()
                    it.responseHeaders.set("Content-Type", "application/json")
                    it.sendResponseHeaders(200, response.size.toLong())
                    it.responseBody.write(response)
                }
            }
            settings(root, server.address.port)
            val input = Files.createDirectory(root.resolve("input"))
            Files.writeString(input.resolve("a.txt"), "Central station operates regional train services.")
            Files.writeString(input.resolve("b.txt"), "Park station has two rail platforms.")
            val result =
                CommandLine(GraphRagCli()).execute(
                    "prompt-tune",
                    "--root",
                    root.toString(),
                    "--selection-method",
                    "top",
                    "--limit",
                    "2",
                    "--min-examples-required",
                    "2",
                    "--domain",
                    "Railway",
                )
            assertEquals(0, result)
            val prompts = IndexConfigLoader.load(root, null).graphConfig.prompts
            assertTrue("STATION" in prompts.loadExtractGraphPrompt())
            assertEquals(2, Regex("A rail station\\.").findAll(prompts.loadExtractGraphPrompt()).count())
            assertTrue("{input_text}" in prompts.loadExtractGraphPrompt())
            assertTrue("Railway" in prompts.loadSummarizeDescriptionsPrompt())
            assertTrue("Use service impact" in prompts.loadCommunityReportPrompt())
        }
    }

    private fun execute(
        root: Path,
        command: String,
        method: String,
    ): Int = CommandLine(GraphRagCli()).execute(command, "--root", root.toString(), "--method", method)

    private fun settings(
        root: Path,
        port: Int,
    ) {
        Files.writeString(
            root.resolve("settings.yaml"),
            """
            completion_models:
              default_completion_model:
                model_provider: openai
                model: fixture
                api_base: http://127.0.0.1:$port/v1
                api_key: fixture
            input_storage:
              type: file
              base_dir: input
            output_storage:
              type: file
              base_dir: output
            snapshots:
              graphml: true
              embeddings: true
            extract_graph:
              max_gleanings: 0
            embed_text:
              names: []
            """.trimIndent(),
        )
    }

    private fun assertColumns(
        root: Path,
        table: String,
        vararg columns: String,
    ) {
        ParquetFileReader.open(LocalInputFile(root.resolve("$table.parquet"))).use { reader ->
            val schema = reader.footer.fileMetaData.schema
            columns.forEach { column -> assertTrue(schema.containsField(column), "$table is missing $column") }
        }
    }

    private fun withServer(test: (HttpServer) -> Unit) {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.start()
        try {
            test(server)
        } finally {
            server.stop(0)
        }
    }

    private fun chatResponse(content: String): String =
        """{"id":"fixture","model":"fixture","choices":[{"index":0,"message":{"role":"assistant","content":${JsonPrimitive(
            content,
        )}},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"""
}
