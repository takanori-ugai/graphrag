@file:Suppress("TooManyFunctions")

package com.microsoft.graphrag.index

import com.microsoft.graphrag.query.QueryModelConfig
import com.microsoft.graphrag.query.QueryModelFactory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import java.nio.file.Path
import java.time.Instant

/** Builds the standard or English NLP indexing workflow. */
fun defaultPipeline(fast: Boolean = false): Pipeline {
    val steps = mutableListOf<Pair<String, WorkflowFunction>>()
    steps += "load_input_documents" to { config, context -> loadInputDocuments(config, context, fast) }
    if (fast) {
        steps += "extract_graph_nlp" to ::extractFastGraph
    } else {
        steps += "extract_graph" to ::extractGraph
        steps += "extract_claims" to ::extractClaims
    }
    steps += "merge_index" to { config, context -> mergeIndex(config, context, fast) }
    if (!fast) steps += "summarize_descriptions" to ::summarizeDescriptions
    steps += "finalize_graph" to { _, context -> finalizeIndexGraph(context) }
    steps += "embed_text" to ::embedText
    steps += "embed_graph" to ::embedGraph
    steps += "build_graph" to ::buildGraph
    steps += "community_detection" to ::communityDetection
    steps += "community_reports" to { config, context -> communityReports(config, context, fast) }
    steps += "write_outputs" to ::writeOutputs
    return SimplePipeline(steps)
}

private val prettyJson = Json { prettyPrint = true }

private inline fun <reified T> stateList(
    state: Map<String, Any?>,
    key: String,
): List<T> = (state[key] as? List<*>)?.filterIsInstance<T>().orEmpty()

private fun GraphRagConfig.chat(workflow: String) =
    QueryModelFactory(rootDir).synchronousChat(completionModels[workflow] ?: QueryModelConfig(null))

private fun GraphRagConfig.embedder() =
    EmbedWorkflow(QueryModelFactory(rootDir).embedding(embeddingModel ?: QueryModelConfig(null)), strict = true)

/**
 * Loads documents from the configured input directory, splits them into chunks, and records the results in the
 * pipeline context.
 *
 * Stores the chunk list under `context.state["chunks"]`, the corresponding text units under
 * `context.state["text_units"]`,
 * and writes a small descriptor file to `context.outputStorage` noting the number of chunks and timestamp.
 *
 * @param config Provides the `inputDir` from which documents are loaded.
 * @param context Pipeline run context where produced artifacts and the descriptor are stored.
 * @return A WorkflowResult whose `result` field is `"documents"`.
 */
private suspend fun loadInputDocuments(
    config: GraphRagConfig,
    context: PipelineRunContext,
    fast: Boolean,
): WorkflowResult {
    val previous = context.previousState
    val method = if (fast) "fast" else "standard"
    if (previous != null) {
        val previousMethod = previous.getTypedValue<String>("index_method") ?: "standard"
        require(previousMethod == method) {
            "The current index uses $previousMethod. Use the matching update method or rebuild with $method."
        }
    }
    context.state["index_method"] = method
    val chunker = config.chunker
    val priorDocuments = previous?.getList<IndexDocument>("documents").orEmpty()
    val priorUnits = previous?.getList<TextUnit>("text_units").orEmpty()
    val knownSources =
        (priorDocuments.map { it.source } + priorUnits.map { it.sourcePath }).mapTo(hashSetOf(), ::sourceIdentity)
    val documents = mutableListOf<IndexDocument>()
    val chunks =
        context.preloadedChunks?.filter { sourceIdentity(it.sourcePath) !in knownSources }
            ?: chunker.loadAndChunk(
                config.inputDir,
                { path -> sourceIdentity(path.toString()) !in knownSources && config.matchesInput(path) },
                documents::add,
            )
    if (context.preloadedChunks != null) {
        val ids = priorUnits.mapTo(hashSetOf()) { it.chunkId }
        require(chunks.all { ids.add(it.id) }) { "Duplicate preloaded chunk ID." }
        documents += chunks.groupBy { it.sourcePath }.map { (source, rows) -> IndexDocument(source, rows.joinToString("\n") { it.text }) }
    }
    if (previous != null && documents.isEmpty() && chunks.isEmpty()) return WorkflowResult(result = "No new documents", stop = true)
    context.state["documents"] = priorDocuments + documents
    context.state["chunks"] = chunks
    context.state["text_units"] = chunker.toTextUnits(chunks)
    context.outputStorage.set("documents_loaded.txt", "Loaded ${chunks.size} chunks at ${Instant.now()}")
    return WorkflowResult(result = "documents")
}

internal fun GraphRagConfig.matchesInput(path: Path): Boolean = filePattern?.containsMatchIn(inputDir.relativize(path).toString()) ?: true

private fun sourceIdentity(path: String): Path = Path.of(path).toAbsolutePath().normalize()

private suspend fun extractFastGraph(
    config: GraphRagConfig,
    context: PipelineRunContext,
): WorkflowResult {
    val result = FastGraphExtraction(config.fastGraph.analyzer).extract(context.state.getList("text_units"))
    context.state["entities"] = result.entities
    context.state["relationships"] = result.relationships
    return WorkflowResult(result = "NLP graph")
}

private fun mergeIndex(
    config: GraphRagConfig,
    context: PipelineRunContext,
    fast: Boolean,
): WorkflowResult {
    val state = context.state
    val previous = context.previousState.orEmpty()
    val newUnits = state.getList<TextUnit>("text_units")
    val unitsByChunk = newUnits.associate { it.chunkId to it.id }

    fun provenance(chunkIds: String) = chunkIds.split(",").mapNotNull { unitsByChunk[it.trim()] }
    val delta =
        GraphExtractResult(
            state.getList<Entity>("entities").map {
                it.copy(textUnitIds = (it.textUnitIds + provenance(it.sourceChunkId)).distinct())
            },
            state.getList<Relationship>("relationships").map {
                it.copy(textUnitIds = (it.textUnitIds + provenance(it.sourceChunkId)).distinct())
            },
        )
    val merged =
        mergeGraph(
            GraphExtractResult(
                if ("raw_entities" in previous) previous.getList("raw_entities") else previous.getList("entities"),
                if ("raw_relationships" in previous) previous.getList("raw_relationships") else previous.getList("relationships"),
            ),
            delta,
            fast,
        )
    val weights =
        if (fast && config.fastGraph.normalizeWeights) {
            normalizeCoOccurrenceWeights(merged.entities, merged.relationships)
        } else {
            merged.relationships
        }
    val weighted =
        merged.copy(
            entities = if (fast) merged.entities.map { it.copy(rank = it.textUnitIds.size.toDouble()) } else merged.entities,
            relationships = weights,
        )
    val finalGraph = if (fast) config.pruneGraph?.apply(weighted) ?: weighted else weighted
    state["raw_entities"] = merged.entities
    state["entities"] = finalGraph.entities
    state["raw_relationships"] = merged.relationships
    state["relationships"] = finalGraph.relationships
    state["text_units"] = previous.getList<TextUnit>("text_units") + newUnits
    state["claims"] = (previous.getList<Claim>("claims") + state.getList<Claim>("claims")).distinct()
    return WorkflowResult(result = "merged graph")
}

/**
 * Extracts entities and relationships from the document chunks in the pipeline context.
 *
 * Stores extracted entities under "entities" and relationships under "relationships" in `context.state`,
 * writes a summary entry "graph_extracted.txt" to `context.outputStorage`, and returns a workflow result
 * indicating the graph extraction step.
 *
 * @return A WorkflowResult whose `result` is `"graph"`.
 */
@Suppress("UnusedParameter")
private suspend fun extractGraph(
    config: GraphRagConfig,
    context: PipelineRunContext,
): WorkflowResult {
    val chunks = stateList<DocumentChunk>(context.state, "chunks")
    val chatModel = config.chat("extract_graph")

    val extractor = ExtractGraphWorkflow(chatModel, config.prompts, strict = true)
    val result = extractor.extract(chunks, config.entityTypes, config.maxGraphGleanings)
    context.state["entities"] = result.entities
    context.state["relationships"] = result.relationships
    context.outputStorage.set(
        "graph_extracted.txt",
        "Extracted ${result.entities.size} entities and ${result.relationships.size} relationships at ${Instant.now()}",
    )
    return WorkflowResult(result = "graph")
}

/**
 * Extracts claims from document chunks, stores them in the pipeline context, and records a descriptor.
 *
 * Extracts claims from the "chunks" entry in context.state, saves the resulting claims back into context.state
 * under the "claims" key, and writes a "claims_extracted.txt" descriptor containing the number of claims and a
 * timestamp.
 *
 * @param context PipelineRunContext used to read chunks and persist extracted claims and the output descriptor.
 * @return A WorkflowResult with result set to "claims".
 */
@Suppress("UnusedParameter")
private suspend fun extractClaims(
    config: GraphRagConfig,
    context: PipelineRunContext,
): WorkflowResult {
    val chunks = stateList<DocumentChunk>(context.state, "chunks")
    if (!config.extractClaims) {
        context.state.remove("claims")
        return WorkflowResult(result = "claims disabled")
    }
    val chatModel = config.chat("extract_claims")
    val claimsWorkflow = ClaimsWorkflow(chatModel, config.prompts, strict = true)
    val claims = claimsWorkflow.extractClaims(chunks)
    context.state["claims"] = claims
    context.outputStorage.set(
        "claims_extracted.txt",
        "Extracted ${claims.size} claims at ${Instant.now()}",
    )
    return WorkflowResult(result = "claims")
}

/**
 * Generates embeddings for the pipeline's document chunks and records the results.
 *
 * Embeds the chunks with the configured embedding model, stores the resulting embeddings in
 * `context.state["text_embeddings"]`,
 * and writes a descriptor to `context.outputStorage` containing the number of embeddings and a timestamp.
 *
 * @return A WorkflowResult with result `"text_embeddings"`.
 */
@Suppress("UnusedParameter")
private suspend fun embedText(
    config: GraphRagConfig,
    context: PipelineRunContext,
): WorkflowResult {
    if ("text_unit_text" !in config.embeddingNames) {
        context.state.remove("text_embeddings")
        return WorkflowResult(result = "text_unit_text embeddings disabled")
    }
    val chunks = stateList<DocumentChunk>(context.state, "chunks")
    val embedder = config.embedder()
    val textEmbeddings =
        embedder.embedChunks(
            chunks,
            progress = { context.callbacks.progress(it) },
            description = "Text embedding progress: ",
        )
    val identity = QueryModelFactory(config.rootDir).embeddingIdentity(config.embeddingModel ?: QueryModelConfig(null))
    val previous = context.previousState
    val reusable = previous?.takeIf { it.getTypedValue<String>("embedding_identity") == identity }
    context.state["embedding_identity"] = identity
    val retained = (reusable?.getList<TextEmbedding>("text_embeddings").orEmpty() + textEmbeddings).associateBy { it.chunkId }
    val missing = context.state.getList<TextUnit>("text_units").filter { it.chunkId !in retained }
    val backfilled = embedder.embedChunks(missing.map { DocumentChunk(it.chunkId, it.sourcePath, it.text) })
    context.state["text_embeddings"] = retained.values.toList() + backfilled
    context.outputStorage.set(
        "text_embeddings.txt",
        "Text embeddings generated for ${textEmbeddings.size} chunks at ${Instant.now()}",
    )
    return WorkflowResult(result = "text_embeddings")
}

/**
 * Generates embeddings for the pipeline's entities, stores the embeddings in the run state, reports progress,
 * and writes a brief output descriptor.
 *
 * @param config GraphRagConfig for the current run.
 * @param context PipelineRunContext used to read entities, report progress, and persist outputs.
 * @return A WorkflowResult with result "entity_embeddings".
 */
@Suppress("UnusedParameter")
private suspend fun embedGraph(
    config: GraphRagConfig,
    context: PipelineRunContext,
): WorkflowResult {
    if ("entity_description" !in config.embeddingNames) {
        context.state.remove("entity_embeddings")
        return WorkflowResult(result = "entity_description embeddings disabled")
    }
    val summaries = stateList<EntitySummary>(context.state, "entity_summaries").associate { it.entityId to it.summary }
    val entities =
        stateList<Entity>(context.state, "entities").map { entity ->
            entity.copy(description = summaries[entity.id]?.takeIf(String::isNotBlank) ?: entity.description)
        }
    val embedder = config.embedder()
    val entityEmbeddings =
        embedder.embedEntities(
            entities,
            progress = { context.callbacks.progress(it) },
            description = "Entity embedding progress: ",
        )
    context.state["entity_embeddings"] = entityEmbeddings
    context.outputStorage.set(
        "graph_embeddings.txt",
        "Entity embeddings generated for ${entityEmbeddings.size} entities at ${Instant.now()}",
    )
    return WorkflowResult(result = "entity_embeddings")
}

/**
 * Generates summaries for extracted entities and updates the workflow state and outputs.
 *
 * Summaries produced for entities are stored in the context under "entity_summaries", the
 * relationships in the context are replaced with the (possibly summarized) relationships,
 * and a brief descriptor noting the number of summaries and timestamp is written to outputStorage.
 *
 * @param context PipelineRunContext used to read inputs from and write artifacts to the pipeline state and
 * output storage.
 * @return `WorkflowResult` with `result` set to "entity_summaries".
 */
@Suppress("UnusedParameter")
private suspend fun summarizeDescriptions(
    config: GraphRagConfig,
    context: PipelineRunContext,
): WorkflowResult {
    val entities = stateList<Entity>(context.state, "entities")
    val relationships = stateList<Relationship>(context.state, "relationships")
    val chatModel = config.chat("summarize_descriptions")
    val summarizer =
        SummarizeDescriptionsWorkflow(
            chatModel,
            config.prompts,
            config.summaryMaxLength,
            config.summaryMaxInputTokens,
            strict = true,
        )
    val textUnits = stateList<TextUnit>(context.state, "text_units")
    val summaries = summarizer.summarize(entities, relationships, textUnits)
    context.state["entity_summaries"] = summaries.entitySummaries
    val descriptions = summaries.entitySummaries.associate { it.entityId to it.summary }
    context.state["entities"] = entities.map { it.copy(description = descriptions[it.id]?.takeIf(String::isNotBlank) ?: it.description) }
    context.state["relationships"] = summaries.relationships
    context.outputStorage.set(
        "entity_summaries.txt",
        "Summarized ${summaries.entitySummaries.size} entities at ${Instant.now()}",
    )
    return WorkflowResult(result = "entity_summaries")
}

@Suppress("UnusedParameter")
private suspend fun buildGraph(
    config: GraphRagConfig,
    context: PipelineRunContext,
): WorkflowResult {
    val entities = stateList<Entity>(context.state, "entities")
    val relationships = stateList<Relationship>(context.state, "relationships")
    val graph = GraphBuilder().buildGraph(entities, relationships)
    context.state["graph"] = graph
    context.outputStorage.set(
        "graph_built.txt",
        "Graph constructed with ${graph.vertexSet().size} nodes at ${Instant.now()}",
    )
    return WorkflowResult(result = "graph_built")
}

/**
 * Writes pipeline artifacts (Parquet files, JSON reports, and a local vector store) to the configured output
 * directory and records an output marker.
 *
 * Serializes community reports as pretty-printed JSON, writes entities, relationships, text embeddings, entity
 * embeddings, community assignments, text units, entity summaries, and claims as Parquet files, saves a
 * LocalVectorStore with text and entity embeddings, and records a timestamped descriptor in the pipeline's
 * output storage.
 *
 * @param config Configuration containing the output directory and other pipeline settings.
 * @param context Pipeline run context holding state and outputStorage used to read artifacts and record the
 * write marker.
 * @return A WorkflowResult with result set to `"outputs_written"`.
 */
@Suppress("UnusedParameter")
private suspend fun writeOutputs(
    config: GraphRagConfig,
    context: PipelineRunContext,
): WorkflowResult {
    val outputDir = (context.outputStorage as? FilePipelineStorage)?.root ?: config.outputDir
    val entities = stateList<Entity>(context.state, "entities")
    val relationships = stateList<Relationship>(context.state, "relationships")
    val writer = ParquetWriterHelper()
    val textEmbeddings = stateList<TextEmbedding>(context.state, "text_embeddings")
    val entityEmbeddings = stateList<EntityEmbedding>(context.state, "entity_embeddings")
    val communities = stateList<CommunityAssignment>(context.state, "communities")
    val reports = stateList<CommunityReport>(context.state, "community_reports")
    val reportEmbeddings = stateList<CommunityReportEmbedding>(context.state, "community_report_embeddings")
    val claims = stateList<Claim>(context.state, "claims")
    val textUnits = stateList<TextUnit>(context.state, "text_units")
    val summaries = stateList<EntitySummary>(context.state, "entity_summaries")
    val reportsJson =
        prettyJson
            .encodeToString(
                kotlinx.serialization.builtins.ListSerializer(CommunityReport.serializer()),
                reports,
            )
    withContext(Dispatchers.IO) {
        writer.writeEntities(outputDir.resolve("entities.parquet"), entities)
        writer.writeRelationships(outputDir.resolve("relationships.parquet"), relationships, entities)
        writer.writeTextEmbeddings(outputDir.resolve("text_embeddings.parquet"), textEmbeddings)
        writer.writeEntityEmbeddings(outputDir.resolve("entity_embeddings.parquet"), entityEmbeddings)
        val hierarchy = context.state.getTypedValue<Map<Int, Int>>("community_hierarchy").orEmpty()
        val rows = finalCommunities(communities, hierarchy, relationships)
        writer.writeCommunities(outputDir.resolve("communities.parquet"), rows)
        writer.writeCommunityReports(outputDir.resolve("community_reports.parquet"), reports, rows)
        writer.writeCommunityReportEmbeddings(outputDir.resolve("community_report_embeddings.parquet"), reportEmbeddings)
        outputDir.resolve("community_reports.json").apply {
            java.nio.file.Files
                .createDirectories(parent)
            java.nio.file.Files
                .writeString(this, reportsJson)
        }
        val documents = context.state.getList<IndexDocument>("documents")
        writer.writeDocuments(outputDir.resolve("documents.parquet"), documents, textUnits)
        if (config.snapshots.graphml) writeGraphml(outputDir.resolve("graph.graphml"), entities, relationships)
        if (config.snapshots.embeddings) {
            val textUnitIds = textUnits.associate { it.chunkId to it.id }
            val reportIds = reports.associate { it.communityId to it.id }
            writer.writeEmbeddingSnapshot(
                outputDir.resolve("embeddings.text_unit_text.parquet"),
                textEmbeddings.mapNotNull { embedding -> textUnitIds[embedding.chunkId]?.let { it to embedding.vector } },
            )
            writer.writeEmbeddingSnapshot(
                outputDir.resolve("embeddings.entity_description.parquet"),
                entityEmbeddings.map { it.entityId to it.vector },
            )
            writer.writeEmbeddingSnapshot(
                outputDir.resolve("embeddings.community_full_content.parquet"),
                reportEmbeddings.mapNotNull { embedding -> reportIds[embedding.communityId]?.let { it to embedding.vector } },
            )
        }
        writer.writeTextUnits(
            outputDir.resolve("text_units.parquet"),
            textUnits,
            entities,
            relationships,
            claims,
            documents.associate { it.source to it.id },
            config.chunker::countTokens,
        )
        writer.writeCovariates(outputDir.resolve("covariates.parquet"), claims)
        writer.writeEntitySummaries(outputDir.resolve("entity_summaries.parquet"), summaries)
        writer.writeClaims(outputDir.resolve("claims.parquet"), claims)
        val vectorStore = LocalVectorStore(outputDir.resolve("vector_store.json"))
        vectorStore.save(textEmbeddings, entityEmbeddings)
    }
    context.outputStorage.set("outputs_written.txt", "Parquet written at ${Instant.now()}")
    return WorkflowResult(result = "outputs_written")
}

@Suppress("UnusedParameter")
private suspend fun communityDetection(
    config: GraphRagConfig,
    context: PipelineRunContext,
): WorkflowResult {
    val entities = stateList<Entity>(context.state, "entities")
    val relationships = stateList<Relationship>(context.state, "relationships")
    val detector = CommunityDetectionWorkflow(config.clustering)
    val detection = detector.detect(entities, relationships)
    val assignments = detection.assignments
    context.state["communities"] = assignments
    val memberships = assignments.groupBy({ it.entityId }, { it.communityId })
    context.state["entities"] = entities.map { it.copy(communityIds = memberships[it.id].orEmpty()) }
    context.state["community_hierarchy"] = detection.hierarchy
    context.outputStorage.set(
        "communities.txt",
        "Detected ${assignments.map { it.communityId }.distinct().size} communities at ${Instant.now()}",
    )
    return WorkflowResult(result = "communities")
}

/**
 * Generate narrative reports for detected communities and store them in the pipeline context.
 *
 * Extracts communities, entities, relationships, text units, claims, and prior reports from the
 * provided PipelineRunContext, runs the CommunityReportWorkflow to produce reports, saves the
 * generated reports back into context.state under "community_reports", and writes a short
 * descriptor to outputStorage.
 *
 * @param config Pipeline configuration used for this workflow step.
 * @param context Mutable pipeline run context holding state and output storage for this run.
 * @return A WorkflowResult whose `result` is "community_reports" after the reports are stored in the context.
 */
@Suppress("UnusedParameter")
private suspend fun communityReports(
    config: GraphRagConfig,
    context: PipelineRunContext,
    fast: Boolean,
): WorkflowResult {
    val communities = stateList<CommunityAssignment>(context.state, "communities")
    val entities = stateList<Entity>(context.state, "entities")
    val relationships = stateList<Relationship>(context.state, "relationships")
    val textUnits = stateList<TextUnit>(context.state, "text_units")
    val claims = stateList<Claim>(context.state, "claims")
    val hierarchy =
        (context.state["community_hierarchy"] as? Map<*, *> ?: emptyMap<Any, Any>())
            .mapNotNull { (k, v) ->
                val key = k as? Int
                val value = v as? Int
                if (key != null) key to value else null
            }.toMap()
    val priorReports = stateList<CommunityReport>(context.state, "community_reports")
    val chatModel = config.chat("community_reports")
    val reporter = CommunityReportWorkflow(chatModel, config.prompts, textOnly = fast, strict = true)
    val reports =
        reporter.generateReports(
            communities,
            entities,
            relationships,
            textUnits,
            claims,
            hierarchy,
            priorReports,
        )
    context.state["community_reports"] = reports
    context.state["community_report_embeddings"] =
        if ("community_full_content" in config.embeddingNames &&
            reports.isNotEmpty()
        ) {
            config.embedder().embedReports(reports)
        } else {
            emptyList()
        }
    context.outputStorage.set(
        "community_reports.txt",
        "Generated ${reports.size} community reports at ${Instant.now()}",
    )
    return WorkflowResult(result = "community_reports")
}
