package com.microsoft.graphrag.query

import com.azure.cosmos.CosmosClient
import com.azure.cosmos.models.CosmosQueryRequestOptions
import com.azure.cosmos.models.SqlQuerySpec
import com.azure.cosmos.util.CosmosPagedIterable
import com.sun.net.httpserver.HttpServer
import io.mockk.every
import io.mockk.mockk
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Rule
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class RemoteSearchParityTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `Azure vector queries honor Python collection field names and authentication`() {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val requests = mutableListOf<Triple<String, String?, String>>()
        server.createContext("/") { exchange ->
            exchange.use {
                val body = it.requestBody.bufferedReader().readText()
                requests += Triple(it.requestURI.path, it.requestHeaders.getFirst("api-key"), body)
                val field = if ("text-collection" in it.requestURI.path) "doc_id" else "id"
                val response = """{"value":[{"$field":"a","@search.score":0.9}]}""".toByteArray()
                it.sendResponseHeaders(200, response.size.toLong())
                it.responseBody.write(response)
            }
        }
        server.start()
        try {
            val root = temporaryFolder.root.toPath()
            Files.writeString(
                root.resolve("settings.yaml"),
                """
                vector_store:
                  type: azure_ai_search
                  url: http://127.0.0.1:${server.address.port}
                  api_key: fixture
                  index_schema:
                    text_unit_text:
                      index_name: text-collection
                      id_field: doc_id
                      vector_field: embedding
                """.trimIndent(),
            )
            val config = checkNotNull(QueryConfigLoader.load(root, null).remoteVectors)
            config.open(root).use { vectors ->
                assertEquals("a", vectors.nearestTextChunks(listOf(0.2, 0.3), 4).single().first)
                assertEquals("a", vectors.nearestEntities(listOf(0.2, 0.3), 4).single().first)
                assertEquals("a", vectors.nearestReports(listOf(0.2, 0.3), 4, setOf("a")).single().first)
            }
            assertEquals(
                listOf(
                    "/indexes/text-collection/docs/search",
                    "/indexes/entity_description/docs/search",
                    "/indexes/community_full_content/docs/search",
                ),
                requests.map { it.first },
            )
            assertEquals(
                "id eq 'a'",
                Json
                    .parseToJsonElement(requests.last().third)
                    .jsonObject
                    .getValue("filter")
                    .jsonPrimitive.content,
            )
            assertTrue(requests.all { it.second == "fixture" })
            val payload = Json.parseToJsonElement(requests.first().third).jsonObject
            assertEquals("\"doc_id\"", payload["select"].toString())
            assertTrue(requests.first().third.contains("\"fields\":\"embedding\""))
            assertTrue(requests.first().third.contains("\"k\":4"))
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun `embedding HTTP request retains whitespace query input`() {
        val input = " \t "
        val captured = java.util.concurrent.LinkedBlockingQueue<String>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/v1/embeddings") { exchange ->
            exchange.use {
                captured += it.requestBody.bufferedReader().readText()
                val body =
                    """{"object":"list","data":[{"object":"embedding","index":0,"embedding":[1.0,0.0]}],"model":"fixture","usage":{"prompt_tokens":1,"total_tokens":1}}"""
                        .toByteArray()
                it.responseHeaders.add("Content-Type", "application/json")
                it.sendResponseHeaders(200, body.size.toLong())
                it.responseBody.write(body)
            }
        }
        server.start()
        try {
            val config =
                QueryModelConfig(
                    model = "fixture",
                    connection = QueryModelConnection(baseUrl = "http://127.0.0.1:${server.address.port}/v1", apiKey = "fixture"),
                )
            val embedder = QueryModelFactory(temporaryFolder.root.toPath()).embedding(config)
            assertTrue(floatArrayOf(1f, 0f).contentEquals(embedder.embedQuery(input)))
            val payload = Json.parseToJsonElement(captured.remove()).jsonObject
            assertEquals(
                input,
                payload
                    .getValue("input")
                    .jsonArray
                    .single()
                    .jsonPrimitive.content,
            )
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun `Cosmos sends a parameterized VectorDistance query to the configured container`() {
        val client = mockk<CosmosClient>(relaxed = true)
        val page = mockk<CosmosPagedIterable<Map<*, *>>>()
        every { page.iterator() } returns mutableListOf<Map<*, *>>(mapOf("id" to "entity", "distance" to 0.15)).iterator()
        val container = client.getDatabase("graph").getContainer("custom")
        every { container.queryItems(any<SqlQuerySpec>(), any<CosmosQueryRequestOptions>(), Map::class.java) } answers {
            val spec = firstArg<SqlQuerySpec>()
            assertTrue("VectorDistance(c.embedding, @embedding)" in spec.queryText)
            assertTrue("c.docId AS id" in spec.queryText)
            assertTrue("TOP 3" in spec.queryText)
            assertEquals(listOf(0.2, 0.5), spec.parameters.single().getValue(List::class.java))
            page
        }
        CosmosVectors(client, "graph", mapOf("entity_description" to QueryVectorSchema("custom", "docId", "embedding")))
            .use { assertEquals(listOf("entity" to 0.15), it.nearestEntities(listOf(0.2, 0.5), 3)) }
    }
}
