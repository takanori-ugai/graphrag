package com.microsoft.graphrag.index

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.openai.OpenAiChatModel
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.runBlocking
import org.junit.Rule
import org.junit.rules.TemporaryFolder
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class GraphConstructionParityTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `extracts Python tuple responses from a project prompt`() =
        runBlocking {
            val root = temporaryFolder.root.toPath()
            val directory = Files.createDirectories(root.resolve("prompts"))
            Files.writeString(
                directory.resolve("extract_graph.txt"),
                "Types {entity_types}; text {input_text}; delimiter {tuple_delimiter}; done {completion_delimiter}.",
            )
            val model = mockk<OpenAiChatModel>()
            val content =
                listOf(
                    """("entity"<|>"Alice"<|>"Person"<|>"An engineer")""",
                    """("entity"<|>"Bob"<|>"Person"<|>"A colleague")""",
                    """("relationship"<|>"Alice"<|>"Bob"<|>"Works with"<|>2.5)""",
                ).joinToString("##") + "<|COMPLETE|>"
            every { model.chat(any<List<ChatMessage>>()) } answers {
                assertTrue(firstArg<List<ChatMessage>>().single().toString().contains("delimiter <|>"))
                ChatResponse.builder().aiMessage(AiMessage(content)).build()
            }
            val extractor = ExtractGraphWorkflow(model, PromptRepository(root), strict = true)
            val result = extractor.extract(listOf(DocumentChunk("chunk", "source", "sample")))
            assertEquals(listOf("ALICE", "BOB"), result.entities.map { it.name })
            assertEquals(2.5, result.relationships.single().weight)
        }

    @Test
    fun `gleaning uses previous responses and adds only new evidence`() =
        runBlocking {
            val model = mockk<OpenAiChatModel>()
            val historySizes = mutableListOf<Int>()
            every { model.chat(any<List<ChatMessage>>()) } answers {
                val messages = firstArg<List<ChatMessage>>()
                historySizes.add(messages.size)
                val content =
                    if (messages.size == 1) {
                        """{"entities":[{"name":"Alice","type":"PERSON"},{"name":"Bob","type":"PERSON"}],"relationships":[{"source":"Alice","target":"Bob","description":"Colleagues","strength":2}]}"""
                    } else {
                        """{"entities":[{"name":"Carol","type":"PERSON"}],"relationships":[{"source":"Alice","target":"Bob","description":"Colleagues","strength":2},{"source":"Alice","target":"Carol","description":"Colleagues","strength":3}]}"""
                    }
                ChatResponse.builder().aiMessage(AiMessage(content)).build()
            }
            val result =
                ExtractGraphWorkflow(
                    model,
                    strict = true,
                ).extract(listOf(DocumentChunk("chunk", "source", "text")), maxGleanings = 1)
            assertEquals(listOf(1, 3), historySizes)
            assertEquals(setOf("ALICE", "BOB", "CAROL"), result.entities.map { it.id }.toSet())
            assertEquals(mapOf("BOB" to 2.0, "CAROL" to 3.0), result.relationships.associate { it.targetId to it.weight })
        }

    @Test
    fun `clustering honors largest component and forms nested communities`() {
        val ids = listOf("A", "B", "C", "D", "E", "F")
        val entities = ids.map { Entity(it, it, "TYPE", "") }
        val edges =
            listOf("A" to "B", "B" to "C", "C" to "D", "E" to "F")
                .map { (left, right) -> Relationship(left, right, "LINK", sourceChunkId = "", weight = 1.0) }
        val detector = CommunityDetectionWorkflow(ClusteringConfig(maxClusterSize = 2, useLargestComponent = true, seed = 42))
        val result = detector.detect(entities, edges)
        assertEquals(result, detector.detect(entities, edges.reversed()))
        assertEquals(setOf("A", "B", "C", "D"), result.assignments.map { it.entityId }.toSet())
        val members = result.assignments.groupBy({ it.communityId }, { it.entityId })
        assertTrue(result.hierarchy.all { (child, parent) -> members.getValue(parent).containsAll(members.getValue(child)) })
        val all = CommunityDetectionWorkflow(ClusteringConfig(useLargestComponent = false)).detect(entities, edges)
        assertEquals(ids.toSet(), all.assignments.map { it.entityId }.toSet())
    }
}
