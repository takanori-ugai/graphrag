package com.microsoft.graphrag.query

import com.azure.identity.DefaultAzureCredentialBuilder
import com.azure.storage.blob.BlobContainerClientBuilder
import com.azure.storage.blob.models.BlobStorageException
import java.nio.file.Files
import java.nio.file.Path

/** Azure Blob location for Parquet tables and other index artifacts. */
class QueryBlobStorage internal constructor(
    private val connectionString: String?,
    private val accountUrl: String?,
    private val containerName: String,
    private val prefix: String,
    private val root: Path,
) {
    internal fun <T> withLocalArtifacts(
        includeVectors: Boolean,
        read: (Path) -> T,
    ): T {
        val env = QueryEnvironment(root)
        val builder = BlobContainerClientBuilder().containerName(env.expand(containerName))
        if (connectionString != null) {
            builder.connectionString(env.expand(connectionString))
        } else {
            requireNotNull(accountUrl) { "Blob output storage requires connection_string or account_url." }
            builder.endpoint(env.expand(accountUrl)).credential(DefaultAzureCredentialBuilder().build())
        }
        val container = builder.buildClient()
        val directory = Files.createTempDirectory("graphrag-query-").toFile()
        try {
            val path = directory.toPath()
            val base = env.expand(prefix).trim('/')
            for (name in ARTIFACTS) {
                if (!includeVectors && ("embedding" in name || name == "vector_store.json")) continue
                val blobName = if (base.isEmpty()) name else "$base/$name"
                try {
                    container.getBlobClient(blobName).downloadToFile(path.resolve(name).toString())
                } catch (error: BlobStorageException) {
                    if (error.errorCode?.toString() != "BlobNotFound") throw error
                }
            }
            require(ARTIFACTS.any { Files.exists(path.resolve(it)) }) { "No index artifacts found in Blob output storage." }
            return read(path)
        } finally {
            directory.deleteRecursively()
        }
    }

    private companion object {
        val ARTIFACTS =
            listOf(
                "text_units.parquet",
                "entities.parquet",
                "relationships.parquet",
                "covariates.parquet",
                "claims.parquet",
                "communities.parquet",
                "community_reports.parquet",
                "community_reports.json",
                "community_hierarchy.json",
                "text_embeddings.parquet",
                "entity_embeddings.parquet",
                "entity_summaries.parquet",
                "community_report_embeddings.parquet",
                "embeddings.text_unit_text.parquet",
                "embeddings.entity_description.parquet",
                "embeddings.community_full_content.parquet",
                "vector_store.json",
                "context.json",
                "stats.json",
            )
    }
}
