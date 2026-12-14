package com.microsoft.graphrag.query

import com.azure.core.credential.TokenRequestContext
import com.azure.cosmos.CosmosClient
import com.azure.cosmos.CosmosClientBuilder
import com.azure.cosmos.models.CosmosQueryRequestOptions
import com.azure.cosmos.models.SqlParameter
import com.azure.cosmos.models.SqlQuerySpec
import com.azure.identity.DefaultAzureCredentialBuilder
import com.microsoft.graphrag.index.VectorSearch
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.put
import java.net.URI
import java.net.URLEncoder
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.charset.StandardCharsets
import java.nio.file.Path
import java.time.Duration

/** Settings for the remote vector backends built into Python GraphRAG. */
class RemoteVectorConfig internal constructor(
    private val type: String,
    private val url: String?,
    private val apiKey: String?,
    private val audience: String?,
    private val connectionString: String?,
    private val databaseName: String?,
    private val schemas: Map<String, QueryVectorSchema>,
) {
    internal fun open(root: Path): RemoteVectorSearch {
        val env = QueryEnvironment(root)
        return when (type) {
            "azure_ai_search" -> {
                val endpoint = required(url, "url", env)
                val key = apiKey?.let(env::expand)?.takeIf(String::isNotBlank)
                val scope = (audience?.let(env::expand) ?: "https://search.azure.com").trimEnd('/')
                AzureSearchVectors(endpoint, key, scope, schemas)
            }

            "lancedb" -> {
                LanceRemoteVectors(required(url, "db_uri", env), schemas)
            }

            "cosmosdb" -> {
                val connection = connectionString?.let(env::expand)
                val parts =
                    connection
                        .orEmpty()
                        .split(';')
                        .filter { '=' in it }
                        .associate { it.substringBefore('=').trim().lowercase() to it.substringAfter('=').trim() }
                val builder = CosmosClientBuilder().gatewayMode()
                if (connection.isNullOrBlank()) {
                    builder.endpoint(required(url, "url", env)).credential(DefaultAzureCredentialBuilder().build())
                } else {
                    val endpoint = requireNotNull(parts["accountendpoint"]) { "Cosmos DB connection_string requires AccountEndpoint." }
                    val key = requireNotNull(parts["accountkey"]) { "Cosmos DB connection_string requires AccountKey." }
                    builder.endpoint(endpoint).key(key)
                }
                val database = required(databaseName, "database_name", env)
                CosmosVectors(builder.buildClient(), database, schemas)
            }

            else -> {
                error("Unsupported remote vector store: $type")
            }
        }
    }

    private fun required(
        value: String?,
        field: String,
        env: QueryEnvironment,
    ): String = requireNotNull(value?.let(env::expand)?.takeIf(String::isNotBlank)) { "vector_store.$field is required for $type." }
}

internal class IncompleteReportScan : IllegalStateException("Report search reached the 1000-candidate scan limit.")

internal abstract class RemoteVectorSearch(
    private val schemas: Map<String, QueryVectorSchema>,
) : VectorSearch,
    AutoCloseable {
    override fun nearestEntities(
        query: List<Double>,
        limit: Int,
    ): List<Pair<String, Double>> = search("entity_description", query, limit)

    override fun nearestTextChunks(
        query: List<Double>,
        limit: Int,
    ): List<Pair<String, Double>> = search("text_unit_text", query, limit)

    open fun nearestReports(
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>,
    ): List<Pair<String, Double>> {
        if (allowedIds.isEmpty() || limit <= 0) return emptyList()
        val target = minOf(limit, allowedIds.size)
        var requested = target.coerceAtMost(1_000)
        while (true) {
            val candidates = search("community_full_content", query, requested)
            val matches = candidates.filter { it.first in allowedIds }.take(target)
            // Existing Python Azure indexes generally do not make the key filterable.
            if (matches.size >= target || candidates.size < requested) return matches
            if (requested == 1_000) throw IncompleteReportScan()
            requested = (requested * 2).coerceAtMost(1_000)
        }
    }

    protected fun search(
        field: String,
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>? = null,
    ): List<Pair<String, Double>> {
        if (limit <= 0 || query.isEmpty()) return emptyList()
        require(query.all(Double::isFinite)) { "Vector search requires a finite query vector." }
        val schema = schemas[field] ?: QueryVectorSchema(field)
        require(FIELD_NAME.matches(schema.idField) && FIELD_NAME.matches(schema.vectorField)) {
            "Invalid vector store field name for $field."
        }
        return if (allowedIds == null) nearest(schema, query, limit) else nearestFiltered(schema, query, limit, allowedIds)
    }

    protected open fun nearestFiltered(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>,
    ): List<Pair<String, Double>> = nearest(schema, query, limit).filter { it.first in allowedIds }

    protected abstract fun nearest(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
    ): List<Pair<String, Double>>

    override fun close() {}

    private companion object {
        val FIELD_NAME = Regex("[A-Za-z_][A-Za-z0-9_]*")
    }
}

internal class AzureSearchVectors(
    private val endpoint: String,
    private val apiKey: String?,
    audience: String,
    schemas: Map<String, QueryVectorSchema>,
) : RemoteVectorSearch(schemas) {
    private val client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(15)).build()
    private val credential by lazy { DefaultAzureCredentialBuilder().build() }
    private val scope = if (audience.endsWith("/.default")) audience else "$audience/.default"

    override fun nearestReports(
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>,
    ): List<Pair<String, Double>> {
        if (allowedIds.isEmpty() || limit <= 0) return emptyList()
        return try {
            search("community_full_content", query, minOf(limit, allowedIds.size), allowedIds)
        } catch (_: NonFilterableKey) {
            super.nearestReports(query, limit, allowedIds)
        }
    }

    private class NonFilterableKey : RuntimeException()

    override fun nearestFiltered(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>,
    ) = searchAzure(schema, query, limit, allowedIds)

    override fun nearest(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
    ) = searchAzure(schema, query, limit, null)

    private fun searchAzure(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>?,
    ): List<Pair<String, Double>> {
        val index = URLEncoder.encode(schema.indexName, StandardCharsets.UTF_8)
        val uri = URI.create("${endpoint.trimEnd('/')}/indexes/$index/docs/search?api-version=2024-07-01")
        val k = limit.coerceAtMost(1_000)
        val payload =
            buildJsonObject {
                if (allowedIds != null) {
                    put("filter", allowedIds.joinToString(" or ") { "${schema.idField} eq '${it.replace("'", "''")}'" })
                    put("vectorFilterMode", "preFilter")
                }
                put("select", schema.idField)
                put("top", k)
                put(
                    "vectorQueries",
                    JsonArray(
                        listOf(
                            buildJsonObject {
                                put("kind", "vector")
                                put("fields", schema.vectorField)
                                put("k", k)
                                put("vector", JsonArray(query.map(::JsonPrimitive)))
                            },
                        ),
                    ),
                )
            }
        val request =
            HttpRequest
                .newBuilder(uri)
                .timeout(Duration.ofSeconds(60))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(payload.toString()))
        if (apiKey == null) {
            val token =
                credential.getToken(TokenRequestContext().addScopes(scope)).block(Duration.ofSeconds(30))
                    ?: error("Azure AI Search credential returned no access token.")
            request.header("Authorization", "Bearer ${token.token}")
        } else {
            request.header("api-key", apiKey)
        }
        val response = client.send(request.build(), HttpResponse.BodyHandlers.ofString())
        if (allowedIds != null && response.statusCode() == 400 && response.body().contains("filterable", ignoreCase = true)) {
            throw NonFilterableKey()
        }
        check(response.statusCode() in 200..299) { "Azure AI Search vector query returned HTTP ${response.statusCode()}." }
        val result = Json.parseToJsonElement(response.body()) as? JsonObject
        val rows = result?.get("value") as? JsonArray ?: error("Azure AI Search vector query returned no result array.")
        return rows.filterIsInstance<JsonObject>().mapNotNull { row ->
            val id = (row[schema.idField] as? JsonPrimitive)?.contentOrNull ?: return@mapNotNull null
            val score = (row["@search.score"] as? JsonPrimitive)?.doubleOrNull ?: return@mapNotNull null
            id to (1.0 - score)
        }
    }
}

internal class CosmosVectors(
    private val client: CosmosClient,
    private val database: String,
    schemas: Map<String, QueryVectorSchema>,
) : RemoteVectorSearch(schemas) {
    override fun nearestReports(
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>,
    ): List<Pair<String, Double>> = if (allowedIds.isEmpty()) emptyList() else search("community_full_content", query, limit, allowedIds)

    override fun nearest(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
    ): List<Pair<String, Double>> = queryContainer(schema, query, limit, null)

    override fun nearestFiltered(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>,
    ): List<Pair<String, Double>> = queryContainer(schema, query, limit, allowedIds)

    private fun queryContainer(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>?,
    ): List<Pair<String, Double>> {
        val distance = "VectorDistance(c.${schema.vectorField}, @embedding)"
        val filter = if (allowedIds == null) "" else " WHERE ARRAY_CONTAINS(@eligibleIds, c.${schema.idField})"
        val statement = "SELECT TOP $limit c.${schema.idField} AS id, $distance AS distance FROM c$filter ORDER BY $distance"
        val parameters = mutableListOf(SqlParameter("@embedding", query))
        if (allowedIds != null) parameters.add(SqlParameter("@eligibleIds", allowedIds.toList()))
        val container = client.getDatabase(database).getContainer(schema.indexName)
        return container
            .queryItems(SqlQuerySpec(statement, parameters), CosmosQueryRequestOptions(), Map::class.java)
            .mapNotNull { row ->
                val id = row["id"] as? String ?: return@mapNotNull null
                val score = (row["distance"] as? Number)?.toDouble() ?: return@mapNotNull null
                id to score
            }
    }

    override fun close() = client.close()
}
