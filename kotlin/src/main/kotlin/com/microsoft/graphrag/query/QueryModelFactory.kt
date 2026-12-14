package com.microsoft.graphrag.query

import com.azure.core.credential.TokenRequestContext
import com.azure.identity.DefaultAzureCredentialBuilder
import dev.langchain4j.model.chat.Capability.RESPONSE_FORMAT_JSON_SCHEMA
import dev.langchain4j.model.chat.request.ResponseFormat
import dev.langchain4j.model.openai.OpenAiChatModel
import dev.langchain4j.model.openai.OpenAiEmbeddingModel
import dev.langchain4j.model.openai.OpenAiStreamingChatModel
import java.nio.file.Path
import java.time.Duration
import java.util.function.Supplier

/** Connection and provider options shared by query completion and embedding models. */
data class QueryModelConnection(
    val provider: String = "openai",
    val baseUrl: String? = null,
    internal val apiKey: String? = null,
    val apiVersion: String? = null,
    val deployment: String? = null,
    val authMethod: String = "api_key",
    val maxCompletionTokens: Int? = null,
    val dimensions: Int? = null,
) {
    override fun toString(): String = "QueryModelConnection(provider=$provider, authMethod=$authMethod)"
}

internal class QueryModelFactory(
    root: Path,
    private val environment: (String) -> String? = System::getenv,
) {
    private val settings = QueryEnvironment(root, environment)
    private val azureCredential by lazy { DefaultAzureCredentialBuilder().build() }

    fun chat(
        config: QueryModelConfig,
        responseFormat: ResponseFormat? = if (config.params.jsonResponse) ResponseFormat.JSON else null,
    ): OpenAiStreamingChatModel {
        val endpoint = endpoint(config, "gpt-4o-mini")
        return OpenAiStreamingChatModel
            .builder()
            .modelName(endpoint.model)
            .baseUrl(endpoint.url)
            .customHeaders(endpoint.headers)
            .customQueryParams(endpoint.query)
            .temperature(config.params.temperature)
            .topP(config.params.topP)
            .maxTokens(config.params.maxTokens)
            .maxCompletionTokens(config.connection.maxCompletionTokens)
            .apply { if (responseFormat != null) responseFormat(responseFormat) }
            .build()
    }

    fun synchronousChat(config: QueryModelConfig): OpenAiChatModel {
        val endpoint = endpoint(config, "gpt-4o-mini")
        return OpenAiChatModel
            .builder()
            .modelName(endpoint.model)
            .baseUrl(endpoint.url)
            .customHeaders(endpoint.headers)
            .customQueryParams(endpoint.query)
            .temperature(config.params.temperature)
            .topP(config.params.topP)
            .maxTokens(config.params.maxTokens)
            .maxCompletionTokens(config.connection.maxCompletionTokens)
            .supportedCapabilities(RESPONSE_FORMAT_JSON_SCHEMA)
            .strictJsonSchema(true)
            .build()
    }

    internal fun embeddingIdentity(config: QueryModelConfig): String {
        val endpoint = endpoint(config, "text-embedding-3-small")
        val fields =
            listOf(config.connection.provider, endpoint.model, endpoint.url, endpoint.query["api-version"], config.connection.dimensions)
        val value = fields.joinToString { "${it.toString().length}:$it" }
        return java.util.HexFormat
            .of()
            .formatHex(
                java.security.MessageDigest
                    .getInstance("SHA-256")
                    .digest(value.toByteArray()),
            )
    }

    fun embedding(config: QueryModelConfig): OpenAiEmbeddingModel {
        val endpoint = endpoint(config, "text-embedding-3-small")
        return OpenAiEmbeddingModel
            .builder()
            .modelName(endpoint.model)
            .baseUrl(endpoint.url)
            .customHeaders(endpoint.headers)
            .customQueryParams(endpoint.query)
            .dimensions(config.connection.dimensions)
            .build()
    }

    private fun endpoint(
        config: QueryModelConfig,
        fallbackModel: String,
    ): Endpoint {
        val connection = config.connection
        val provider = connection.provider
        require(provider in SUPPORTED_PROVIDERS) { "Unsupported query model provider: $provider" }
        val headers = headers(connection)
        val model = config.model?.let(settings::expand) ?: fallbackModel
        val baseUrl = connection.baseUrl?.let(settings::expand)?.trimEnd('/')
        val apiVersion = connection.apiVersion?.let(settings::expand)
        val query = apiVersion?.let { mapOf("api-version" to it) }.orEmpty()
        return when (provider) {
            "azure" -> {
                val deployment = connection.deployment?.let(settings::expand) ?: model
                require(DEPLOYMENT_NAME.matches(deployment)) { "Invalid Azure deployment name." }
                require(!baseUrl.isNullOrBlank()) { "Azure query models require api_base." }
                require(!apiVersion.isNullOrBlank()) { "Azure query models require api_version." }
                Endpoint(deployment, "$baseUrl/openai/deployments/$deployment", headers, query)
            }

            "azure_ai", "azure_inference" -> {
                require(!baseUrl.isNullOrBlank()) { "Azure inference query models require api_base." }
                Endpoint(model, baseUrl, headers, query)
            }

            else -> {
                Endpoint(model, baseUrl, headers, query)
            }
        }
    }

    private fun headers(connection: QueryModelConnection): Supplier<Map<String, String>> {
        val provider = connection.provider
        return when (connection.authMethod) {
            "api_key" -> {
                val fallbackKey = if (provider == "openai") "OPENAI_API_KEY" else "AZURE_API_KEY"
                val key =
                    (connection.apiKey?.let(settings::expand) ?: settings.lookup(fallbackKey))
                        ?.takeIf(String::isNotBlank) ?: error("Configure api_key or set $fallbackKey for $provider.")
                val headers = if (provider == "openai") mapOf("Authorization" to "Bearer $key") else mapOf("api-key" to key)
                Supplier { headers }
            }

            "azure_managed_identity" -> {
                require(provider != "openai" && connection.apiKey == null) {
                    "Azure managed identity requires an Azure model and an omitted api_key."
                }
                val scope = TokenRequestContext().addScopes("https://cognitiveservices.azure.com/.default")
                Supplier {
                    val token =
                        azureCredential.getToken(scope).block(Duration.ofSeconds(30))
                            ?: error("Azure credential returned no access token.")
                    mapOf("Authorization" to "Bearer ${token.token}")
                }
            }

            else -> {
                error("Unsupported query model authentication: ${connection.authMethod}")
            }
        }
    }

    private class Endpoint(
        val model: String,
        val url: String?,
        val headers: Supplier<Map<String, String>>,
        val query: Map<String, String>,
    )

    private companion object {
        val DEPLOYMENT_NAME = Regex("[A-Za-z0-9_.-]+")
        val SUPPORTED_PROVIDERS = setOf("openai", "azure", "azure_ai", "azure_inference")
    }
}
