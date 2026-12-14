package com.microsoft.graphrag.query

import org.apache.arrow.memory.RootAllocator
import org.lance.Dataset
import org.lance.index.DistanceType
import org.lance.ipc.Query
import org.lance.ipc.ScanOptions

/** Search a native Lance collection on an object store using the SDK's credentials and nearest operator. */
internal class LanceRemoteVectors(
    private val uri: String,
    schemas: Map<String, QueryVectorSchema>,
) : RemoteVectorSearch(schemas) {
    override fun nearestReports(
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>,
    ) = if (allowedIds.isEmpty()) emptyList() else search("community_full_content", query, limit, allowedIds)

    override fun nearest(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
    ) = queryCollection(schema, query, limit, null)

    override fun nearestFiltered(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>,
    ) = queryCollection(schema, query, limit, allowedIds)

    private fun queryCollection(
        schema: QueryVectorSchema,
        query: List<Double>,
        limit: Int,
        allowedIds: Set<String>?,
    ): List<Pair<String, Double>> {
        require(COLLECTION_NAME.matches(schema.indexName)) { "Invalid LanceDB collection name." }
        val nearest =
            Query
                .Builder()
                .setColumn(schema.vectorField)
                .setKey(query.map(Double::toFloat).toFloatArray())
                .setK(limit)
                .setDistanceType(DistanceType.L2)
                .build()
        val scan =
            ScanOptions
                .Builder()
                .columns(listOf(schema.idField))
                .apply {
                    if (allowedIds != null) {
                        val literals = allowedIds.joinToString { "'${it.replace("'", "''")}'" }
                        filter("${schema.idField} IN ($literals)").prefilter(true)
                    }
                }.nearest(nearest)
                .build()
        val collection = "${uri.trimEnd('/')}/${schema.indexName}.lance"
        return RootAllocator().use { allocator ->
            Dataset.open().uri(collection).allocator(allocator).build().use { dataset ->
                dataset.newScan(scan).use { scanner ->
                    scanner.scanBatches().use { batches ->
                        buildList {
                            while (batches.loadNextBatch()) {
                                val batch = batches.vectorSchemaRoot
                                val ids = batch.getVector(schema.idField)
                                val scores = batch.getVector("_distance")
                                for (row in 0 until batch.rowCount) {
                                    val id = ids.getObject(row)?.toString() ?: continue
                                    val score = scores.getObject(row) as? Number ?: continue
                                    add(id to score.toDouble())
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private companion object {
        val COLLECTION_NAME = Regex("[A-Za-z0-9_.-]+")
    }
}
