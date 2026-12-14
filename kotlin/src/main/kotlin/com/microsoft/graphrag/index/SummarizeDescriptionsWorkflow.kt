package com.microsoft.graphrag.index

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.EncodingType
import com.microsoft.graphrag.fittingPrefix
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.openai.OpenAiChatModel
import dev.langchain4j.service.AiServices
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

/**
 * Summarizes entity and relationship descriptions using an LLM.
 *
 * @property chatModel Chat model used to generate summaries.
 * @property prompts Repository that provides prompt templates.
 * @property maxSummaryLength Maximum summary length in characters.
 * @property maxInputTokens Token budget for input descriptions.
 */
class SummarizeDescriptionsWorkflow(
    private val chatModel: OpenAiChatModel,
    private val prompts: PromptRepository = PromptRepository(),
    private val maxSummaryLength: Int = 120,
    private val maxInputTokens: Int = 800,
    private val strict: Boolean = false,
) {
    private val summarizer = AiServices.create(Summarizer::class.java, chatModel)

    /**
     * Generates summaries for entities and relationships.
     *
     * @param entities Entities to summarize.
     * @param relationships Relationships to summarize.
     * @param textUnits Text units used for contextual snippets.
     * @return SummarizationResult containing entity summaries and updated relationships.
     */
    @Suppress("UNUSED_PARAMETER")
    fun summarize(
        entities: List<Entity>,
        relationships: List<Relationship>,
        textUnits: List<TextUnit>,
    ): SummarizationResult {
        val entitySummaries =
            entities.map { entity ->
                val summary = summarizeDescriptions(entity.name, descriptions(entity.description))
                EntitySummary(entityId = entity.id, summary = summary)
            }
        val summarizedRelationships =
            relationships.map { relationship ->
                val label = Json.encodeToString(listOf(relationship.sourceId, relationship.targetId))
                val summary = summarizeDescriptions(label, descriptions(relationship.description))
                relationship.copy(description = summary.ifBlank { relationship.description })
            }
        return SummarizationResult(entitySummaries, summarizedRelationships)
    }

    private fun descriptions(value: String?): List<String> =
        value
            .orEmpty()
            .lineSequence()
            .map(String::trim)
            .filter(String::isNotEmpty)
            .distinct()
            .sorted()
            .toList()

    private val tokenizer = Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.O200K_BASE)

    private fun summarizeDescriptions(
        idLabel: String,
        descriptions: List<String>,
    ): String {
        if (descriptions.size <= 1) return descriptions.firstOrNull().orEmpty()
        val template = prompts.loadSummarizeDescriptionsPrompt()
        val overhead = tokenizer.countTokensOrdinary(render(template, idLabel, emptyList()))
        val available = maxInputTokens - overhead
        require(available >= 16) { "summarize_descriptions.max_input_tokens is smaller than the prompt budget." }
        val batch = mutableListOf<String>()

        fun fits(values: List<String>): Boolean = tokenizer.countTokensOrdinary(render(template, idLabel, values)) <= maxInputTokens
        for (description in descriptions) {
            if (batch.isNotEmpty() && !fits(batch + description)) {
                val summary = callModel(render(template, idLabel, batch))
                if (summary.isBlank()) return descriptions.joinToString(" ")
                batch.clear()
                batch +=
                    fittingPrefix(summary) {
                        tokenizer.countTokensOrdinary(render(template, idLabel, listOf(it))) <=
                            overhead + available / 2
                    }
            }
            val candidate = fittingPrefix(description) { fits(batch + it) }
            if (candidate.isBlank()) return descriptions.joinToString(" ")
            batch += candidate
        }
        return callModel(render(template, idLabel, batch)).ifBlank { descriptions.joinToString(" ") }
    }

    private fun render(
        template: String,
        idLabel: String,
        descriptions: List<String>,
    ): String =
        template
            .replace("{entity_name}", idLabel)
            .replace("{max_length}", maxSummaryLength.toString())
            .replace("{description_list}", Json.encodeToString(descriptions))

    private fun callModel(prompt: String): String {
        val response =
            runCatching { summarizer.chat(prompt) }.getOrElse {
                if (strict || it is kotlinx.coroutines.CancellationException) throw it
                null
            }
        return response?.trim().orEmpty()
    }

    private interface Summarizer {
        @dev.langchain4j.service.SystemMessage(
            "You are an information extraction assistant. Summarize entity and relationship descriptions as instructed.",
        )
        fun chat(
            @dev.langchain4j.service.UserMessage userMessage: String,
        ): String?
    }
}

/**
 * Summary output for entities and relationships.
 *
 * @property entitySummaries Summaries for entities.
 * @property relationships Relationships with summarized descriptions.
 */
data class SummarizationResult(
    val entitySummaries: List<EntitySummary>,
    val relationships: List<Relationship>,
)
