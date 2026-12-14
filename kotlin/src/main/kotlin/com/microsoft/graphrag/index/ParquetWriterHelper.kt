package com.microsoft.graphrag.index

import blue.strategic.parquet.ValueWriter
import kotlinx.serialization.json.Json
import org.apache.parquet.example.data.simple.SimpleGroupFactory
import org.apache.parquet.hadoop.ParquetFileWriter
import org.apache.parquet.hadoop.example.ExampleParquetWriter
import org.apache.parquet.io.LocalOutputFile
import org.apache.parquet.schema.LogicalTypeAnnotation
import org.apache.parquet.schema.MessageType
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName
import org.apache.parquet.schema.Types
import java.nio.file.Files
import java.nio.file.Path

/**
 * Writes index artifacts to Parquet files.
 */
@Suppress("TooManyFunctions")
class ParquetWriterHelper {
    /**
     * Writes entity records to a Parquet file.
     *
     * @param path Output file path.
     * @param entities Entities to write.
     */
    fun writeEntities(
        path: Path,
        entities: List<Entity>,
    ) {
        val schema =
            message("Entity") {
                addField(requiredString("id"))
                addField(requiredString("name"))
                addField(requiredString("title"))
                addField(optionalInt("human_readable_id"))
                addField(optionalInt("degree"))
                addField(requiredInt("frequency"))
                addField(requiredString("type"))
                addField(requiredString("sourceChunkId"))
                addField(optionalString("description"))
                addField(optionalString("shortId"))
                addField(optionalDouble("rank"))
                addField(repeatedString("text_unit_ids"))
                addField(Types.repeated(PrimitiveTypeName.INT32).named("community_ids"))
                addField(optionalString("attributes"))
            }
        write(path, schema, entities) { e, w ->
            w.write("id", e.id)
            w.write("name", e.name)
            w.write("title", e.name)
            e.shortId?.toIntOrNull()?.let { w.write("human_readable_id", it) }
            e.rank?.toInt()?.let { w.write("degree", it) }
            w.write("frequency", e.textUnitIds.size)
            w.write("type", e.type)
            w.write("sourceChunkId", e.sourceChunkId)
            e.description?.let { w.write("description", it) }
            e.shortId?.let { w.write("shortId", it) }
            e.rank?.let { w.write("rank", it) }
            e.textUnitIds.forEach { w.write("text_unit_ids", it) }
            e.communityIds.forEach { w.write("community_ids", it) }
            if (e.attributes.isNotEmpty()) w.write("attributes", Json.encodeToString(e.attributes))
        }
    }

    /**
     * Writes relationship records to a Parquet file.
     *
     * @param path Output file path.
     * @param relationships Relationships to write.
     */
    fun writeRelationships(
        path: Path,
        relationships: List<Relationship>,
        entities: List<Entity> = emptyList(),
    ) {
        val titleById = entities.associate { it.id to it.name }
        val schema =
            message("Relationship") {
                addField(requiredString("sourceId"))
                addField(requiredString("targetId"))
                addField(requiredString("source"))
                addField(requiredString("target"))
                addField(optionalInt("human_readable_id"))
                addField(optionalInt("combined_degree"))
                addField(requiredString("type"))
                addField(optionalString("description"))
                addField(requiredString("sourceChunkId"))
                addField(optionalString("id"))
                addField(optionalString("shortId"))
                addField(optionalDouble("weight"))
                addField(optionalDouble("rank"))
                addField(repeatedString("text_unit_ids"))
                addField(optionalString("attributes"))
            }
        write(path, schema, relationships) { r, w ->
            w.write("sourceId", r.sourceId)
            w.write("targetId", r.targetId)
            w.write("source", titleById[r.sourceId] ?: r.sourceId)
            w.write("target", titleById[r.targetId] ?: r.targetId)
            r.shortId?.toIntOrNull()?.let { w.write("human_readable_id", it) }
            r.rank?.toInt()?.let { w.write("combined_degree", it) }
            w.write("type", r.type)
            w.write("description", r.description ?: "")
            w.write("sourceChunkId", r.sourceChunkId)
            r.id?.let { w.write("id", it) }
            r.shortId?.let { w.write("shortId", it) }
            r.weight?.let { w.write("weight", it) }
            r.rank?.let { w.write("rank", it) }
            r.textUnitIds.forEach { w.write("text_unit_ids", it) }
            if (r.attributes.isNotEmpty()) w.write("attributes", Json.encodeToString(r.attributes))
        }
    }

    /**
     * Writes text embeddings to a Parquet file.
     *
     * @param path Output file path.
     * @param embeddings Text embeddings to write.
     */
    fun writeTextEmbeddings(
        path: Path,
        embeddings: List<TextEmbedding>,
    ) {
        val schema =
            message("TextEmbedding") {
                addField(requiredString("chunkId"))
                addField(repeatedDouble("vector"))
            }
        write(path, schema, embeddings) { e, w ->
            w.write("chunkId", e.chunkId)
            e.vector.forEach { v -> w.write("vector", v) }
        }
    }

    /**
     * Writes entity embeddings to a Parquet file.
     *
     * @param path Output file path.
     * @param embeddings Entity embeddings to write.
     */
    fun writeEntityEmbeddings(
        path: Path,
        embeddings: List<EntityEmbedding>,
    ) {
        val schema =
            message("EntityEmbedding") {
                addField(requiredString("entityId"))
                addField(repeatedDouble("vector"))
            }
        write(path, schema, embeddings) { e, w ->
            w.write("entityId", e.entityId)
            e.vector.forEach { v -> w.write("vector", v) }
        }
    }

    /** Writes embeddings keyed by the community identifier used by DRIFT. */
    fun writeCommunityReportEmbeddings(
        path: Path,
        embeddings: List<CommunityReportEmbedding>,
    ) {
        val schema =
            message("CommunityReportEmbedding") {
                addField(requiredInt("communityId"))
                addField(repeatedDouble("vector"))
            }
        write(path, schema, embeddings) { embedding, writer ->
            writer.write("communityId", embedding.communityId)
            embedding.vector.forEach { writer.write("vector", it) }
        }
    }

    /**
     * Writes community assignments to a Parquet file.
     *
     * @param path Output file path.
     * @param assignments Community assignments to write.
     */
    fun writeCommunityAssignments(
        path: Path,
        assignments: List<CommunityAssignment>,
    ) {
        val schema =
            message("CommunityAssignment") {
                addField(requiredString("entityId"))
                addField(requiredInt("communityId"))
            }
        write(path, schema, assignments) { c, w ->
            w.write("entityId", c.entityId)
            w.write("communityId", c.communityId)
        }
    }

    /**
     * Writes claims to a Parquet file.
     *
     * @param path Output file path.
     * @param claims Claims to write.
     */
    fun writeClaims(
        path: Path,
        claims: List<Claim>,
    ) {
        val schema =
            message("Claim") {
                addField(requiredString("subject"))
                addField(requiredString("object"))
                addField(requiredString("claimType"))
                addField(requiredString("status"))
                addField(requiredString("startDate"))
                addField(requiredString("endDate"))
                addField(requiredString("description"))
                addField(requiredString("sourceText"))
                addField(optionalString("text_unit_id"))
            }
        write(path, schema, claims) { c, w ->
            w.write("subject", c.subject)
            w.write("object", c.`object`)
            w.write("claimType", c.claimType)
            w.write("status", c.status)
            w.write("startDate", c.startDate)
            w.write("endDate", c.endDate)
            w.write("description", c.description)
            w.write("sourceText", c.sourceText)
            c.textUnitId?.let { w.write("text_unit_id", it) }
        }
    }

    /**
     * Writes text units to a Parquet file.
     *
     * @param path Output file path.
     * @param textUnits Text units to write.
     */
    fun writeTextUnits(
        path: Path,
        textUnits: List<TextUnit>,
        entities: List<Entity> = emptyList(),
        relationships: List<Relationship> = emptyList(),
        claims: List<Claim> = emptyList(),
        documentIds: Map<String, String> = emptyMap(),
        countTokens: (String) -> Int = DocumentChunker()::countTokens,
    ) {
        val entitiesByUnit = reverseReferences(entities) { it.id to it.textUnitIds }
        val edgesByUnit = reverseReferences(relationships) { it.id.orEmpty() to it.textUnitIds }
        val claimsByUnit = reverseReferences(claims) { it.covariateId() to listOfNotNull(it.textUnitId) }
        val schema =
            message("TextUnit") {
                listOf("id", "chunkId", "text", "sourcePath").forEach { addField(requiredString(it)) }
                addField(optionalString("document_id"))
                listOf("human_readable_id", "n_tokens").forEach { addField(requiredInt(it)) }
                listOf("entity_ids", "relationship_ids", "covariate_ids").forEach { addField(repeatedString(it)) }
            }
        write(path, schema, textUnits.withIndex().toList()) { (index, unit), w ->
            w.write("id", unit.id)
            w.write("chunkId", unit.chunkId)
            w.write("text", unit.text)
            w.write("sourcePath", unit.sourcePath)
            documentIds[unit.sourcePath]?.let { w.write("document_id", it) }
            w.write("human_readable_id", index)
            w.write("n_tokens", countTokens(unit.text))
            entitiesByUnit[unit.id].orEmpty().forEach { w.write("entity_ids", it) }
            edgesByUnit[unit.id].orEmpty().forEach { w.write("relationship_ids", it) }
            claimsByUnit[unit.id].orEmpty().forEach { w.write("covariate_ids", it) }
        }
    }

    private fun <T> reverseReferences(
        rows: List<T>,
        mapping: (T) -> Pair<String, List<String>>,
    ): Map<String, Set<String>> {
        val result = mutableMapOf<String, MutableSet<String>>()
        rows.forEach { row ->
            val (id, units) = mapping(row)
            if (id.isNotEmpty()) units.forEach { result.getOrPut(it) { linkedSetOf() }.add(id) }
        }
        return result
    }

    internal fun writeEmbeddingSnapshot(
        path: Path,
        rows: List<Pair<String, List<Double>>>,
    ) {
        val schema =
            message("EmbeddingSnapshot") {
                addField(requiredString("id"))
                addField(repeatedDouble("embedding"))
            }
        write(path, schema, rows) { (id, vector), w ->
            w.write("id", id)
            vector.forEach { w.write("embedding", it) }
        }
    }

    internal fun writeDocuments(
        path: Path,
        documents: List<IndexDocument>,
        units: List<TextUnit>,
    ) {
        val bySource = units.groupBy({ it.sourcePath }, { it.id })
        val schema =
            message("Document") {
                listOf("id", "title", "text", "raw_data").forEach { addField(requiredString(it)) }
                addField(optionalString("creation_date"))
                addField(requiredInt("human_readable_id"))
                addField(repeatedString("text_unit_ids"))
            }
        write(path, schema, documents.withIndex().toList()) { (index, document), w ->
            w.write("id", document.id)
            w.write("title", document.source)
            w.write("text", document.text)
            w.write("raw_data", "{}")
            w.write("human_readable_id", index)
            bySource[document.source].orEmpty().forEach { w.write("text_unit_ids", it) }
        }
    }

    internal fun writeCovariates(
        path: Path,
        claims: List<Claim>,
    ) {
        val schema =
            message("Covariate") {
                listOf(
                    "id",
                    "covariate_type",
                    "type",
                    "description",
                    "subject_id",
                    "object_id",
                    "status",
                    "start_date",
                    "end_date",
                    "source_text",
                ).forEach { addField(requiredString(it)) }
                addField(optionalString("text_unit_id"))
                addField(requiredInt("human_readable_id"))
            }
        write(path, schema, claims.withIndex().toList()) { (index, claim), w ->
            w.write("id", claim.covariateId())
            w.write("human_readable_id", index)
            w.write("covariate_type", "claim")
            w.write("type", claim.claimType)
            w.write("description", claim.description)
            w.write("subject_id", claim.subject)
            w.write("object_id", claim.`object`)
            w.write("status", claim.status)
            w.write("start_date", claim.startDate)
            w.write("end_date", claim.endDate)
            w.write("source_text", claim.sourceText)
            claim.textUnitId?.let { w.write("text_unit_id", it) }
        }
    }

    internal fun writeCommunities(
        path: Path,
        communities: List<FinalCommunity>,
    ) {
        val schema =
            message("Community") {
                communityFields()
                listOf("entity_ids", "relationship_ids", "text_unit_ids").forEach { addField(repeatedString(it)) }
            }
        write(path, schema, communities) { community, w ->
            w.write("id", stableIndexId("community", *community.entities.toTypedArray(), community.level.toString()))
            w.write("title", "Community ${community.id}")
            writeCommunityFields(w, community)
            community.entities.forEach { w.write("entity_ids", it) }
            community.relationships.forEach { w.write("relationship_ids", it) }
            community.textUnits.forEach { w.write("text_unit_ids", it) }
        }
    }

    internal fun writeCommunityReports(
        path: Path,
        reports: List<CommunityReport>,
        communities: List<FinalCommunity>,
    ) {
        val byId = communities.associateBy { it.id }
        val schema =
            message("CommunityReport") {
                communityFields()
                listOf("summary", "full_content", "rating_explanation", "full_content_json").forEach { addField(optionalString(it)) }
                addField(optionalDouble("rank"))
                addField(
                    Types
                        .optionalList()
                        .element(
                            Types
                                .optionalGroup()
                                .addField(optionalString("summary"))
                                .addField(optionalString("explanation"))
                                .named("element"),
                        ).named("findings"),
                )
            }
        write(path, schema, reports) { report, w ->
            w.write("id", report.id ?: stableIndexId("report", report.communityId.toString()))
            w.write("title", report.title ?: "Community ${report.communityId}")
            writeCommunityFields(w, byId.getValue(report.communityId))
            w.write("summary", report.summary)
            report.fullContent?.let { w.write("full_content", it) }
            report.ratingExplanation?.let { w.write("rating_explanation", it) }
            report.fullContentJson?.let { w.write("full_content_json", it) }
            report.rank?.let { w.write("rank", it) }
            report.findingsJson?.let { w.write("findings", ReportFindings(it)) }
        }
    }

    private data class ReportFindings(
        val json: String,
    )

    private fun Types.MessageTypeBuilder.communityFields() {
        listOf("id", "title", "period").forEach { addField(requiredString(it)) }
        listOf("community", "human_readable_id", "level", "parent", "size").forEach { addField(requiredInt(it)) }
        addField(Types.repeated(PrimitiveTypeName.INT32).named("children"))
    }

    private fun writeCommunityFields(
        writer: ValueWriter,
        community: FinalCommunity,
    ) {
        writer.write("community", community.id)
        writer.write("human_readable_id", community.id)
        writer.write("level", community.level)
        writer.write("parent", community.parent)
        writer.write("period", community.period)
        writer.write("size", community.entities.size)
        community.children.forEach { writer.write("children", it) }
    }

    /**
     * Writes entity summaries to a Parquet file.
     *
     * @param path Output file path.
     * @param summaries Entity summaries to write.
     */
    fun writeEntitySummaries(
        path: Path,
        summaries: List<EntitySummary>,
    ) {
        val schema =
            message("EntitySummary") {
                addField(requiredString("entityId"))
                addField(requiredString("summary"))
            }
        write(path, schema, summaries) { s, w ->
            w.write("entityId", s.entityId)
            w.write("summary", s.summary)
        }
    }

    private fun requiredString(name: String) = Types.required(PrimitiveTypeName.BINARY).`as`(LogicalTypeAnnotation.stringType()).named(name)

    private fun optionalString(name: String) = Types.optional(PrimitiveTypeName.BINARY).`as`(LogicalTypeAnnotation.stringType()).named(name)

    private fun repeatedString(name: String) = Types.repeated(PrimitiveTypeName.BINARY).`as`(LogicalTypeAnnotation.stringType()).named(name)

    private fun optionalInt(name: String) = Types.optional(PrimitiveTypeName.INT32).named(name)

    private fun optionalDouble(name: String) = Types.optional(PrimitiveTypeName.DOUBLE).named(name)

    private fun repeatedDouble(name: String) = Types.repeated(PrimitiveTypeName.DOUBLE).named(name)

    private fun requiredInt(name: String) = Types.required(PrimitiveTypeName.INT32).named(name)

    private fun message(
        name: String,
        build: Types.MessageTypeBuilder.() -> Unit,
    ): MessageType {
        val builder = Types.buildMessage()
        build(builder)
        return builder.named(name)
    }

    private fun <T> write(
        path: Path,
        schema: MessageType,
        records: List<T>,
        dehydrator: (T, ValueWriter) -> Unit,
    ) {
        ensureParent(path)
        val factory = SimpleGroupFactory(schema)
        ExampleParquetWriter
            .builder(LocalOutputFile(path))
            .withType(schema)
            .withWriteMode(ParquetFileWriter.Mode.OVERWRITE)
            .build()
            .use { writer ->
                records.forEach { record ->
                    val group = factory.newGroup()
                    dehydrator(record) { field, value ->
                        when (value) {
                            is String -> group.add(field, value)
                            is Int -> group.add(field, value)
                            is Double -> group.add(field, value)
                            is ReportFindings -> writeFindings(group.addGroup(field), value)
                            else -> error("Unsupported Parquet value for $field: ${value?.javaClass}")
                        }
                    }
                    writer.write(group)
                }
            }
    }

    private fun writeFindings(
        group: org.apache.parquet.example.data.Group,
        findings: ReportFindings,
    ) {
        val array = Json.parseToJsonElement(findings.json) as? kotlinx.serialization.json.JsonArray ?: return
        array.filterIsInstance<kotlinx.serialization.json.JsonObject>().forEach { finding ->
            val item = group.addGroup("list").addGroup("element")
            listOf("summary", "explanation").forEach { key ->
                (finding[key] as? kotlinx.serialization.json.JsonPrimitive)?.content?.let { item.add(key, it) }
            }
        }
    }

    private fun ensureParent(path: Path) {
        val parent = path.parent ?: return
        if (!Files.exists(parent)) {
            Files.createDirectories(parent)
        }
    }
}
