package com.microsoft.graphrag.index

import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.openai.OpenAiChatModel
import io.github.oshai.kotlinlogging.KotlinLogging
import tools.jackson.databind.ObjectMapper
import tools.jackson.module.kotlin.jacksonObjectMapper

/**
 * Extracts claims from document chunks using an LLM.
 *
 * @property chatModel Chat model used for claim extraction.
 * @property prompts Repository that provides prompt templates.
 * @property objectMapper Mapper used to parse JSON responses.
 */
class ClaimsWorkflow(
    private val chatModel: OpenAiChatModel,
    private val prompts: PromptRepository = PromptRepository(),
    private val objectMapper: ObjectMapper = jacksonObjectMapper(),
    private val strict: Boolean = false,
) {
    /**
     * Extracts claims from the provided document chunks.
     *
     * @param chunks Document chunks to process.
     * @param entitySpecs Entity type spec string inserted into the prompt.
     * @param claimDescription Claim description inserted into the prompt.
     * @return List of extracted claims.
     */
    fun extractClaims(
        chunks: List<DocumentChunk>,
        entitySpecs: String = "ORGANIZATION,PERSON,GPE",
        claimDescription: String = "Any claims or facts that could be relevant to information discovery.",
    ): List<Claim> {
        val claims = mutableListOf<Claim>()
        val basePrompt = prompts.loadExtractClaimsPrompt()
        for (chunk in chunks) {
            val prompt =
                basePrompt
                    .replace("{entity_specs}", entitySpecs)
                    .replace("{claim_description}", claimDescription)
                    .replace("{input_text}", chunk.text)
            val extracted =
                runCatching {
                    extractClaimsJson(prompt)
                }.getOrElse {
                    if (strict || it is kotlinx.coroutines.CancellationException) throw it
                    logger.warn { "Failed to parse claims JSON: ${it.message}" }
                    emptyList()
                }
            logger.debug { "Claims parsed for chunk ${chunk.id}: ${extracted.size}" }
            claims += extracted.map { it.copy(textUnitId = "tu-${chunk.id}") }
        }
        return claims
    }

    @Suppress("ReturnCount")
    private fun extractClaimsJson(prompt: String): List<Claim> {
        val messages =
            listOf<ChatMessage>(
                UserMessage(prompt),
            )
        val response = chat(messages)
        val json = extractJsonArray(response)
        if (strict) requireNotNull(json) { "Claim extraction did not return a JSON array." }
        if (json == null) return emptyList()
        return runCatching {
            objectMapper.readValue(json, Array<Claim>::class.java).toList()
        }.getOrElse {
            if (strict || it is kotlinx.coroutines.CancellationException) throw it
            logger.warn { "Claims JSON decode failed: ${it.message}" }
            emptyList()
        }
    }

    private fun extractJsonArray(text: String): String? {
        val start = text.indexOf('[')
        val end = text.lastIndexOf(']')
        if (start == -1 || end == -1 || end <= start) return null
        return text.substring(start, end + 1)
    }

    private fun chat(messages: List<ChatMessage>): String =
        runCatching { chatModel.chat(messages).aiMessage().text() }
            .getOrElse {
                if (strict || it is kotlinx.coroutines.CancellationException) throw it
                logger.warn { "Claim extraction chat failed: ${it.message}" }
                ""
            }

    companion object {
        private val logger = KotlinLogging.logger {}
    }
}
