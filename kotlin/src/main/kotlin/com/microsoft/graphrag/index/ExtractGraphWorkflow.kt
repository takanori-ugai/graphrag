package com.microsoft.graphrag.index

import com.fasterxml.jackson.annotation.JsonIgnoreProperties
import com.fasterxml.jackson.annotation.JsonProperty
import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.openai.OpenAiChatModel
import io.github.oshai.kotlinlogging.KotlinLogging
import tools.jackson.databind.ObjectMapper
import tools.jackson.module.kotlin.jacksonObjectMapper

/**
 * Extracts entities and relationships from document chunks using an LLM.
 *
 * @property chatModel Chat model used for extraction.
 * @property prompts Repository that provides prompt templates.
 * @property objectMapper Mapper used to parse JSON responses.
 */
class ExtractGraphWorkflow(
    private val chatModel: OpenAiChatModel,
    private val prompts: PromptRepository = PromptRepository(),
    private val objectMapper: ObjectMapper = jacksonObjectMapper(),
    private val strict: Boolean = false,
) {
    /**
     * Extracts entities and relationships from the provided document chunks using the configured extraction model.
     *
     * The prompt requests JSON output with entities and relationships; the response is parsed into
     * aggregated entities and relationships.
     */
    suspend fun extract(
        chunks: List<DocumentChunk>,
        entityTypes: List<String> = DEFAULT_ENTITY_TYPES,
        maxGleanings: Int = 0,
    ): GraphExtractResult {
        val entities = linkedMapOf<String, EntityAccumulator>()
        val relationships = linkedMapOf<Pair<String, String>, RelationshipAccumulator>()

        val entityTypesValue = entityTypes.joinToString(",")
        require(maxGleanings >= 0) { "extract_graph.max_gleanings must be nonnegative." }
        val promptTemplate = prompts.loadExtractGraphPrompt()
        val instructions = promptTemplate.substringBefore("-Examples-").substringBefore("Examples:")
        val tupleMode =
            when (instructions.lineSequence().first().trim()) {
                "Response format: JSON" -> false
                "Response format: tuples" -> true
                else -> "{tuple_delimiter}" in instructions || "Format each entity as (\"entity\"<|>" in instructions
            }

        for (chunk in chunks) {
            val prompt =
                fieldPattern.replace(promptTemplate) { field ->
                    val literal = field.groupValues[1]
                    if (literal.isNotEmpty()) {
                        "{$literal}"
                    } else {
                        when (field.groupValues[2]) {
                            "entity_types" -> entityTypesValue
                            "tuple_delimiter" -> TUPLE_DELIMITER
                            "record_delimiter" -> RECORD_DELIMITER
                            "completion_delimiter" -> COMPLETION_DELIMITER
                            else -> chunk.text
                        }
                    }
                }
            val messages = mutableListOf<ChatMessage>(UserMessage(prompt))
            for (round in 0..maxGleanings) {
                val response = chat(messages)
                val parsed = if (tupleMode) parseTuples(response) else parseJson(response)
                accumulate(parsed, chunk.id, entities, relationships)
                if (round == maxGleanings) break
                messages += AiMessage(response)
                if (round > 0 && tupleMode) {
                    messages += UserMessage("Are there still omitted entities? Answer Y or N only.")
                    val decision = chat(messages)
                    if (!decision.trim().equals("Y", ignoreCase = true)) break
                    messages += AiMessage(decision)
                }
                val format = if (tupleMode) "the same tuple format and delimiters" else "the same JSON format"
                val empty = if (tupleMode) COMPLETION_DELIMITER else "empty arrays"
                messages +=
                    UserMessage(
                        "Find any omitted entities or relationships in the original text. Return only additional records " +
                            "in $format. Return $empty if nothing was missed.",
                    )
            }
        }

        return GraphExtractResult(
            entities = entities.values.map { it.toEntity() },
            relationships = relationships.values.map { it.toRelationship() },
        )
    }

    private fun chat(messages: List<ChatMessage>): String =
        runCatching { chatModel.chat(messages).aiMessage().text() }
            .getOrElse {
                if (strict || it is kotlinx.coroutines.CancellationException) throw it
                logger.warn { "Graph extraction chat failed: ${it.message}" }
                ""
            }

    private fun parseJson(raw: String): GraphExtractionResponse {
        val json = extractJsonObject(raw)
        if (strict) requireNotNull(json) { "Graph extraction did not return a JSON object." }
        if (json == null) return GraphExtractionResponse()
        return runCatching { objectMapper.readValue(json, GraphExtractionResponse::class.java) }.getOrElse {
            if (strict || it is kotlinx.coroutines.CancellationException) throw it
            logger.warn { "Graph extraction JSON decode failed: ${it.message}" }
            GraphExtractionResponse()
        }
    }

    private fun parseTuples(raw: String): GraphExtractionResponse {
        val entities = mutableListOf<GraphEntity>()
        val relationships = mutableListOf<GraphRelationship>()
        raw.substringBefore(COMPLETION_DELIMITER).split(RECORD_DELIMITER).forEach { record ->
            val fields =
                record
                    .trim()
                    .removeSurrounding("(", ")")
                    .split(TUPLE_DELIMITER)
                    .map { it.trim().trim('"') }
            when {
                fields.firstOrNull() == "entity" && fields.size >= 4 -> {
                    entities.add(GraphEntity(fields[1], fields[2], fields[3]))
                }

                fields.firstOrNull() == "relationship" && fields.size >= 5 -> {
                    relationships.add(GraphRelationship(fields[1], fields[2], fields[3], fields.last().toDoubleOrNull()))
                }
            }
        }
        if (strict) {
            require(entities.isNotEmpty() || relationships.isNotEmpty() || COMPLETION_DELIMITER in raw) {
                "Graph extraction did not return valid Python tuples."
            }
        }
        return GraphExtractionResponse(entities, relationships)
    }

    private fun accumulate(
        parsed: GraphExtractionResponse,
        sourceChunkId: String,
        entities: MutableMap<String, EntityAccumulator>,
        relationships: MutableMap<Pair<String, String>, RelationshipAccumulator>,
    ) {
        parsed.entities.forEach { entity ->
            val name = cleanString(entity.name).uppercase()
            val type = cleanString(entity.type).uppercase()
            val description = cleanString(entity.description ?: "")
            if (name.isBlank()) return@forEach
            val acc = entities.getOrPut(name) { EntityAccumulator(name = name) }
            acc.type = if (type.isNotBlank()) type else acc.type
            acc.addDescription(description)
            acc.addSourceChunkId(sourceChunkId)
        }

        parsed.relationships.forEach { rel ->
            val source = cleanString(rel.source).uppercase()
            val target = cleanString(rel.target).uppercase()
            val type = cleanString(rel.type ?: "related_to").uppercase()
            val description = cleanString(rel.description ?: "")
            val weight = rel.strength ?: 1.0
            if (source.isBlank() || target.isBlank()) return@forEach
            val key = source to target
            val acc = relationships.getOrPut(key) { RelationshipAccumulator(source = source, target = target) }
            acc.addType(type)
            acc.addDescription(description)
            acc.addSourceChunkId(sourceChunkId)
            acc.addWeight(sourceChunkId, description, weight)
        }
    }

    private fun cleanString(value: String): String = value.trim().replace(CONTROL_CHAR_REGEX, "")

    private fun extractJsonObject(text: String): String? {
        val fenced = extractFromCodeFence(text)
        if (fenced != null) return fenced
        return extractBalancedJson(text)
    }

    private fun extractFromCodeFence(text: String): String? {
        val fenceRegex = Regex("```(?:json)?\\s*([\\s\\S]*?)\\s*```", RegexOption.IGNORE_CASE)
        val match =
            fenceRegex
                .findAll(text)
                .firstOrNull { it.groupValues[1].contains('{') }
                ?: return null
        return extractBalancedJson(match.groupValues[1])
    }

    @Suppress("NestedBlockDepth", "ReturnCount")
    private fun extractBalancedJson(text: String): String? {
        val start = text.indexOf('{')
        if (start == -1) return null
        var depth = 0
        var inString = false
        var escape = false
        for (i in start until text.length) {
            val c = text[i]
            if (inString) {
                if (escape) {
                    escape = false
                } else {
                    when (c) {
                        '\\' -> escape = true
                        '"' -> inString = false
                    }
                }
                continue
            }
            when (c) {
                '"' -> {
                    inString = true
                }

                '{' -> {
                    depth++
                }

                '}' -> {
                    depth--
                    if (depth == 0) return text.substring(start, i + 1)
                }
            }
        }
        return null
    }

    private data class EntityAccumulator(
        val name: String,
        var type: String = "",
    ) {
        private val descriptions = linkedSetOf<String>()
        private val sourceChunkIds = linkedSetOf<String>()

        fun addDescription(description: String) {
            if (description.isNotBlank()) descriptions += description
        }

        fun addSourceChunkId(chunkId: String) {
            if (chunkId.isNotBlank()) sourceChunkIds += chunkId
        }

        fun toEntity(): Entity =
            Entity(
                id = name,
                name = name,
                type = type,
                description = descriptions.joinToString("\n").ifBlank { null },
                sourceChunkId = sourceChunkIds.joinToString(", "),
            )
    }

    private data class RelationshipAccumulator(
        val source: String,
        val target: String,
    ) {
        var type: String = "related_to"
        private val evidence = linkedMapOf<Pair<String, String>, Double>()

        fun addWeight(
            chunkId: String,
            description: String,
            weight: Double,
        ) {
            val key = chunkId to description
            evidence[key] = maxOf(evidence[key] ?: weight, weight)
        }

        private val descriptions = linkedSetOf<String>()
        private val sourceChunkIds = linkedSetOf<String>()

        fun addType(value: String) {
            if (value.isNotBlank()) type = value
        }

        fun addDescription(description: String) {
            if (description.isNotBlank()) descriptions += description
        }

        fun addSourceChunkId(chunkId: String) {
            if (chunkId.isNotBlank()) sourceChunkIds += chunkId
        }

        fun toRelationship(): Relationship =
            Relationship(
                sourceId = source,
                targetId = target,
                type = type,
                description = descriptions.joinToString("\n").ifBlank { null },
                sourceChunkId = sourceChunkIds.joinToString(", "),
                weight = evidence.values.sum(),
            )
    }

    companion object {
        private const val FIELDS = "entity_types|tuple_delimiter|record_delimiter|completion_delimiter|input_text"
        private val fieldPattern = Regex("""\{\{($FIELDS)}}|\{($FIELDS)}""")

        internal fun escapeExample(value: String): String = Regex("""\{($FIELDS)}""").replace(value) { "{${it.value}}" }

        private const val TUPLE_DELIMITER = "<|>"
        private const val RECORD_DELIMITER = "##"
        private const val COMPLETION_DELIMITER = "<|COMPLETE|>"
        private val logger = KotlinLogging.logger {}
        private val CONTROL_CHAR_REGEX = Regex("[\\x00-\\x1f\\x7f-\\x9f]")
        private val DEFAULT_ENTITY_TYPES = listOf("organization", "person", "geo", "event")
    }
}

@JsonIgnoreProperties(ignoreUnknown = true)
private data class GraphExtractionResponse(
    @param:JsonProperty("entities") val entities: List<GraphEntity> = emptyList(),
    @param:JsonProperty("relationships") val relationships: List<GraphRelationship> = emptyList(),
)

@JsonIgnoreProperties(ignoreUnknown = true)
private data class GraphEntity(
    @param:JsonProperty("name") val name: String,
    @param:JsonProperty("type") val type: String,
    @param:JsonProperty("description") val description: String? = null,
)

@JsonIgnoreProperties(ignoreUnknown = true)
private data class GraphRelationship(
    @param:JsonProperty("source") val source: String,
    @param:JsonProperty("target") val target: String,
    @param:JsonProperty("description") val description: String? = null,
    @param:JsonProperty("strength") val strength: Double? = null,
    @param:JsonProperty("type") val type: String? = null,
)
