package com.microsoft.graphrag.query

import org.apache.arrow.memory.RootAllocator
import org.lance.Dataset
import org.lance.ipc.ScanOptions
import java.nio.file.Files
import java.nio.file.Path

/** Reads Python GraphRAG's local LanceDB collections using the Lance Java SDK. */
data class QueryLanceStore(
    val directory: Path,
    val schemas: Map<String, QueryVectorSchema> = emptyMap(),
) {
    internal fun <T> read(
        field: String,
        convert: (String, List<Double>) -> T?,
    ): List<T> {
        val schema = schemas[field] ?: QueryVectorSchema(field)
        val datasetPath = directory.resolve("${schema.indexName}.lance")
        if (!Files.isDirectory(datasetPath)) return emptyList()
        val scan = ScanOptions.Builder().columns(listOf(schema.idField, schema.vectorField)).build()
        return RootAllocator().use { allocator ->
            Dataset.open().uri(datasetPath.toString()).allocator(allocator).build().use { dataset ->
                dataset.newScan(scan).use { scanner ->
                    scanner.scanBatches().use { reader ->
                        buildList {
                            while (reader.loadNextBatch()) {
                                val batch = reader.vectorSchemaRoot
                                val ids = batch.getVector(schema.idField)
                                val vectors = batch.getVector(schema.vectorField)
                                for (row in 0 until batch.rowCount) {
                                    val id = ids.getObject(row)?.toString() ?: continue
                                    val vector = vectors.getObject(row) as? List<*> ?: continue
                                    convert(id, vector.map { (it as Number).toDouble() })?.let(::add)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

data class QueryVectorSchema(
    val indexName: String,
    val idField: String = "id",
    val vectorField: String = "vector",
)
