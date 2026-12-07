package com.microsoft.graphrag.query

import dev.langchain4j.model.embedding.EmbeddingModel
import dev.langchain4j.model.embedding.request.EmbeddingRequest

internal fun EmbeddingModel.embedQuery(text: String): FloatArray =
    if (text.isBlank()) {
        // embed(String) constructs a TextSegment, which rejects whitespace-only input.
        embed(EmbeddingRequest.builder().input(text).build()).embeddings().single().vector()
    } else {
        embed(text).content().vector()
    }
