package com.microsoft.graphrag.index

/** Read-only nearest-neighbor retrieval. Results are ordered by increasing distance. */
interface VectorSearch {
    fun nearestEntities(
        query: List<Double>,
        limit: Int = 5,
    ): List<Pair<String, Double>>

    fun nearestTextChunks(
        query: List<Double>,
        limit: Int = 5,
    ): List<Pair<String, Double>>
}
