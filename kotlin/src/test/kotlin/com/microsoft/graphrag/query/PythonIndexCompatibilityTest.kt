package com.microsoft.graphrag.query

import com.microsoft.graphrag.index.IndexConfigLoader
import com.sun.net.httpserver.HttpServer
import org.apache.arrow.memory.RootAllocator
import org.apache.arrow.vector.Float4Vector
import org.apache.arrow.vector.VarCharVector
import org.apache.arrow.vector.VectorSchemaRoot
import org.apache.arrow.vector.complex.FixedSizeListVector
import org.apache.arrow.vector.ipc.ArrowStreamReader
import org.apache.arrow.vector.ipc.ArrowStreamWriter
import org.apache.arrow.vector.types.pojo.FieldType
import org.apache.parquet.example.data.Group
import org.apache.parquet.example.data.simple.SimpleGroupFactory
import org.apache.parquet.hadoop.example.ExampleParquetWriter
import org.apache.parquet.hadoop.metadata.CompressionCodecName
import org.apache.parquet.schema.MessageTypeParser
import org.junit.Rule
import org.junit.rules.TemporaryFolder
import org.lance.Dataset
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.net.InetSocketAddress
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.LinkedBlockingQueue
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import org.apache.hadoop.fs.Path as HadoopPath

class PythonIndexCompatibilityTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `uses Python settings for query and index commands`() {
        val root = temporaryFolder.root.toPath()
        Files.writeString(
            root.resolve("settings.yaml"),
            """
            completion_models:
              default_completion_model:
                model_provider: openai
                model: default-chat
              azure_chat:
                model_provider: azure
                model: azure-model
                api_base: https://example.invalid
                api_version: 2024-10-21
                azure_deployment_name: chat-deployment
                call_args:
                  max_completion_tokens: 50
            embedding_models:
              default_embedding_model:
                model_provider: openai
                model: default-embedding
              azure_embedding:
                model_provider: azure
                model: azure-model
                call_args:
                  dimensions: 12
            input_storage:
              type: file
              base_dir: corpus
            output_storage:
              type: file
              base_dir: artifacts
            vector_store:
              type: lancedb
              db_uri: vectors
            local_search:
              completion_model_id: azure_chat
              embedding_model_id: azure_embedding
            extract_graph:
              completion_model_id: azure_chat
            extract_claims:
              enabled: false
            chunking:
              type: tokens
              size: 2
              overlap: 1
              encoding_model: o200k_base
            """.trimIndent(),
        )
        val query = QueryConfigLoader.load(root, null)
        assertEquals("default-chat", query.basic.chat?.model)
        assertEquals(
            "chat-deployment",
            query.local.chat
                ?.connection
                ?.deployment,
        )
        assertEquals(
            50,
            query.local.chat
                ?.connection
                ?.maxCompletionTokens,
        )
        assertEquals(12, query.embeddingConfigs["local"]?.connection?.dimensions)
        assertEquals("default-embedding", query.embeddingConfigs["basic"]?.model)
        assertEquals(root.resolve("artifacts"), query.indexes.single().path)
        assertEquals(
            root.resolve("vectors"),
            query.indexes
                .single()
                .lanceStore
                ?.directory,
        )

        val index = IndexConfigLoader.load(root, null).graphConfig
        assertEquals(root.resolve("corpus"), index.inputDir)
        assertEquals(root.resolve("artifacts"), index.outputDir)
        assertEquals("azure-model", index.completionModels["extract_graph"]?.model)
        assertFalse(index.extractClaims)
        assertEquals(listOf("one two", " two three"), index.chunker.chunkText("one two three", "source").map { it.text })
    }

    @Test
    fun `loads Python parquet list columns and resolves graph identifiers`() {
        val root = temporaryFolder.root.toPath()
        write(root, "text_units", "required binary id (STRING); required binary text (STRING);") {
            append("id", "unit").append("text", "text")
        }
        write(
            root,
            "entities",
            """
            required binary id (STRING);
            required binary title (STRING);
            optional int64 human_readable_id;
            optional int64 degree;
            optional group text_unit_ids (LIST) { repeated group list { optional binary element (STRING); } }
            """,
        ) {
            append("id", "entity").append("title", "ENTITY").append("human_readable_id", 7L).append("degree", 3L)
            addGroup("text_unit_ids").addGroup("list").append("element", "unit")
        }
        write(root, "relationships", "required binary source (STRING); required binary target (STRING);") {
            append("source", "ENTITY").append("target", "ENTITY")
        }
        write(
            root,
            "communities",
            """
            required int64 community;
            required int64 parent;
            optional group entity_ids (LIST) { repeated group list { optional binary element (STRING); } }
            """,
        ) {
            append("community", 3L).append("parent", 2L)
            addGroup("entity_ids").addGroup("list").append("element", "entity")
        }
        write(
            root,
            "community_reports",
            """
            required binary id (STRING);
            required int64 community;
            required binary summary (STRING);
            optional binary full_content (STRING);
            """,
        ) {
            append("id", "report").append("community", 3L).append("summary", "summary").append("full_content", "report body")
        }
        write(
            root,
            "embeddings.text_unit_text",
            "required binary id (STRING); optional group embedding (LIST) { repeated group list { optional float element; } }",
        ) {
            append("id", "unit")
            addGroup("embedding").addGroup("list").append("element", 0.5f)
        }
        val data = QueryIndexLoader(root).load()
        val entity = data.entities.single()
        assertEquals("unit", data.textUnits.single().chunkId)
        assertEquals("ENTITY", entity.name)
        assertEquals("7", entity.shortId)
        assertEquals(3.0, entity.rank)
        assertEquals(listOf("unit"), entity.textUnitIds)
        assertEquals("entity", data.relationships.single().sourceId)
        assertEquals("entity", data.communities.single().entityId)
        assertEquals(mapOf(3 to 2), data.communityHierarchy)
        assertEquals("report body", data.communityReports.single().fullContent)
        assertEquals(listOf(0.5), data.textEmbeddings.single().vector)
        assertTrue(data.covariates.isEmpty())
    }

    @Test
    fun `loads the checked in Python and Kotlin index fixtures`() {
        val python = QueryIndexLoader(Path.of("../tests/verbs/data")).load(includeVectors = false)
        val kotlin = QueryIndexLoader(Path.of("sample-index/output")).load()

        assertTrue(python.textUnits.isNotEmpty())
        assertTrue(python.entities.any { it.textUnitIds.isNotEmpty() })
        assertTrue(python.communityReports.isNotEmpty())
        assertTrue(python.relationships.isNotEmpty())
        assertTrue(python.textEmbeddings.isEmpty())
        assertTrue(kotlin.textUnits.isNotEmpty())
        assertTrue(kotlin.textEmbeddings.isNotEmpty())
    }

    @Test
    fun `lets a local override replace Azure Blob storage`() {
        val root = temporaryFolder.root.toPath()
        Files.writeString(
            root.resolve("settings.yaml"),
            """
            output_storage:
              type: blob
              container_name: test
              base_dir: run/output
              account_url: https://example.invalid
            """.trimIndent(),
        )
        assertNotNull(
            QueryConfigLoader
                .load(root, null)
                .indexes
                .single()
                .blob,
        )
        val override = root.resolve("offline")
        assertEquals(QueryIndexConfig("offline", override), QueryConfigLoader.load(root, null, listOf(override)).indexes.single())
    }

    @Test
    fun `reads a native LanceDB vector collection`() {
        val root = temporaryFolder.root.toPath()
        write(root, "text_units", "required binary id (STRING); required binary text (STRING);") {
            append("id", "unit").append("text", "text")
        }
        val directory = Files.createDirectories(root.resolve("lancedb"))
        RootAllocator().use { allocator ->
            val vector = FixedSizeListVector.empty("vector", 2, allocator)
            val elements =
                vector
                    .addOrGetVector<Float4Vector>(
                        FieldType.nullable(org.apache.arrow.vector.types.Types.MinorType.FLOAT4.type),
                    ).vector
            VectorSchemaRoot
                .of(VarCharVector("id", allocator), vector)
                .use { batch ->
                    batch.allocateNew()
                    (batch.getVector("id") as VarCharVector).setSafe(0, "unit".toByteArray())
                    vector.setNotNull(0)
                    elements.setSafe(0, 0.25f)
                    elements.setSafe(1, 0.5f)
                    batch.rowCount = 1
                    val output = ByteArrayOutputStream()
                    ArrowStreamWriter(batch, null, output).use { writer -> writer.writeBatch() }
                    ArrowStreamReader(ByteArrayInputStream(output.toByteArray()), allocator).use { reader ->
                        Dataset
                            .write()
                            .allocator(allocator)
                            .reader(reader)
                            .uri(directory.resolve("text_unit_text.lance").toString())
                            .execute()
                            .close()
                    }
                }
        }
        val data = QueryIndexLoader(root).load()
        assertEquals(listOf(0.25, 0.5), data.textEmbeddings.single().vector)
        LanceRemoteVectors(directory.toUri().toString(), emptyMap()).use {
            assertEquals(listOf("unit" to 0.0), it.nearestTextChunks(listOf(0.25, 0.5), 1))
        }
    }

    @Test
    fun `sends Azure embedding deployment version and project API key`() {
        val root = temporaryFolder.root.toPath()
        Files.writeString(root.resolve(".env"), "PROJECT_EMBEDDING_KEY=fixture-key")
        val requests = LinkedBlockingQueue<Pair<String, String>>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { exchange ->
            exchange.use {
                requests.add(it.requestURI.toString() to it.requestHeaders.getFirst("api-key").orEmpty())
                val body = """{"data":[{"index":0,"embedding":[0.25,0.5]}],"usage":{"prompt_tokens":1,"total_tokens":1}}"""
                val bytes = body.toByteArray()
                it.responseHeaders.set("Content-Type", "application/json")
                it.sendResponseHeaders(200, bytes.size.toLong())
                it.responseBody.write(bytes)
            }
        }
        server.start()
        try {
            val factory = QueryModelFactory(root) { null }
            val config =
                QueryModelConfig(
                    model = "embedding-model",
                    connection =
                        QueryModelConnection(
                            provider = "azure",
                            baseUrl = "http://127.0.0.1:${server.address.port}",
                            apiKey = "\${PROJECT_EMBEDDING_KEY}",
                            apiVersion = "fixture-version",
                            deployment = "embedding-deployment",
                        ),
                )
            val vector =
                factory
                    .embedding(config)
                    .embed("sample")
                    .content()
                    .vector()
            assertEquals(listOf(0.25f, 0.5f), vector.toList())
            assertEquals(
                "/openai/deployments/embedding-deployment/embeddings?api-version=fixture-version" to "fixture-key",
                requests.single(),
            )
        } finally {
            server.stop(0)
        }
    }

    private fun write(
        directory: Path,
        table: String,
        fields: String,
        content: Group.() -> Unit,
    ) {
        val schema = MessageTypeParser.parseMessageType("message record { $fields }")
        val row = SimpleGroupFactory(schema).newGroup().apply(content)
        ExampleParquetWriter
            .builder(HadoopPath(directory.resolve("$table.parquet").toString()))
            .withType(schema)
            .withCompressionCodec(CompressionCodecName.SNAPPY)
            .build()
            .use { it.write(row) }
    }
}
