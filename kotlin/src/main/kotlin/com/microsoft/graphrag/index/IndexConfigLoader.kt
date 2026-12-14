package com.microsoft.graphrag.index

import com.fasterxml.jackson.annotation.JsonProperty
import com.microsoft.graphrag.query.QueryConfigLoader
import com.microsoft.graphrag.query.QueryEnvironment
import com.microsoft.graphrag.query.findSettings
import tools.jackson.databind.DeserializationFeature
import tools.jackson.databind.ObjectMapper
import tools.jackson.dataformat.yaml.YAMLFactory
import tools.jackson.dataformat.yaml.YAMLMapper
import tools.jackson.module.kotlin.kotlinModule
import java.nio.file.Path

/**
 * Resolved index configuration for the application.
 *
 * @property graphConfig GraphRag settings derived from the resolved paths.
 */
data class IndexConfig(
    val graphConfig: GraphRagConfig,
)

/**
 * Loads index configuration from a YAML file under the provided root.
 */
object IndexConfigLoader {
    private val mapper: ObjectMapper =
        YAMLMapper
            .builder(YAMLFactory())
            .addModule(kotlinModule {})
            .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false)
            .build()

    /**
     * Loads configuration from `settings.yaml` (or an explicit config path) and resolves directories.
     *
     * @param root Project root used to resolve relative paths.
     * @param configPath Optional explicit config file path; defaults to `root/settings.yaml`.
     * @param overrideOutputDir Optional explicit output directory override.
     * @return IndexConfig containing a GraphRagConfig with resolved `rootDir`, `inputDir`, `outputDir`, and `updateOutputDir`.
     */
    fun load(
        root: Path,
        configPath: Path?,
        overrideOutputDir: Path? = null,
    ): IndexConfig {
        val resolvedRoot = root.toAbsolutePath().normalize()
        val settingsPath = findSettings(resolvedRoot, configPath)
        val raw = settingsPath?.let { mapper.readValue(it.toFile(), RawIndexConfig::class.java) } ?: RawIndexConfig()
        val (completionModels, embeddingModel, promptTuningModel) = QueryConfigLoader.loadIndexModels(settingsPath)
        require(raw.input?.type == null || raw.input.type == "text") { "Kotlin indexing currently supports text input." }
        require((raw.inputStorage ?: raw.input?.storage)?.type in setOf(null, "file")) {
            "Kotlin indexing currently supports local file input storage."
        }
        require(overrideOutputDir != null || raw.outputStorage?.type in setOf(null, "file")) {
            "Kotlin indexing currently supports local file output storage."
        }
        require(raw.updateOutputStorage?.type in setOf(null, "file")) {
            "Kotlin indexing currently supports local file update storage."
        }

        val configRoot = raw.rootDir?.let { resolvedRoot.resolve(it).normalize() } ?: resolvedRoot
        val inputDir =
            resolveBaseDir(
                configRoot,
                raw.inputStorage?.baseDir ?: raw.input?.storage?.baseDir ?: raw.input?.baseDir,
                "input",
            )

        val outputDir =
            overrideOutputDir?.toAbsolutePath()?.normalize()
                ?: resolveBaseDir(
                    configRoot,
                    raw.outputStorage?.baseDir ?: raw.output?.baseDir,
                    "output",
                )

        val updateOutputDir =
            resolveBaseDir(configRoot, raw.updateOutputStorage?.baseDir, "update_output")
        val chunking = raw.chunking
        require(chunking == null || chunking.type == "tokens") { "Unsupported indexing chunker type: ${chunking?.type}" }

        return IndexConfig(
            graphConfig =
                GraphRagConfig(
                    rootDir = configRoot,
                    inputDir = inputDir,
                    outputDir = outputDir,
                    updateOutputDir = updateOutputDir,
                    completionModels = completionModels,
                    embeddingModel = embeddingModel,
                    promptTuningModel = promptTuningModel,
                    fastGraph = raw.fastGraph ?: FastGraphConfig(),
                    clustering = raw.clustering ?: ClusteringConfig(),
                    snapshots = raw.snapshots ?: IndexSnapshots(),
                    maxGraphGleanings = raw.extractGraph?.maxGleanings ?: 1,
                    summaryMaxLength = raw.summarizeDescriptions?.maxLength ?: 500,
                    summaryMaxInputTokens = raw.summarizeDescriptions?.maxInputTokens ?: 4_000,
                    pruneGraph = raw.pruneGraph,
                    filePattern = raw.input?.filePattern?.toRegex(),
                    entityTypes = raw.extractGraph?.entityTypes ?: listOf("organization", "person", "geo", "event"),
                    prompts =
                        PromptRepository(
                            configRoot,
                            mapOf(
                                "extract_graph.txt" to raw.extractGraph?.prompt,
                                "extract_claims.txt" to raw.extractClaims?.prompt,
                                "summarize_descriptions.txt" to raw.summarizeDescriptions?.prompt,
                                "community_report_graph.txt" to raw.communityReports?.graphPrompt,
                                "community_report_text.txt" to raw.communityReports?.textPrompt,
                            ).mapNotNull { (file, path) -> path?.let { file to it } }.toMap(),
                        ),
                    embeddingNames = raw.embedText?.names?.toSet() ?: DEFAULT_EMBEDDING_NAMES,
                    extractClaims = raw.extractClaims?.enabled ?: (raw.outputStorage == null),
                    chunker =
                        if (chunking == null) {
                            DocumentChunker()
                        } else {
                            DocumentChunker(
                                chunkSize = chunking.size,
                                overlap = chunking.overlap,
                                encodingModel = chunking.encodingModel,
                            )
                        },
                ),
        )
    }

    /**
     * Resolve a base directory path using an optional configured value, falling back to a default when absent.
     *
     * @param root The base directory to resolve relative `configured` paths against.
     * @param configured Optional directory string; if blank this function uses `fallback`.
     * If absolute, it is used as-is; otherwise it is resolved against `root`.
     * @param fallback Directory name to use when `configured` is blank.
     * @return The resolved, normalized `Path` to use as the base directory.
     */
    internal fun resolveBaseDir(
        root: Path,
        configured: String?,
        fallback: String,
    ): Path {
        val value = configured?.trim()?.let(QueryEnvironment(root)::expand).orEmpty()
        val path =
            if (value.isBlank()) {
                root.resolve(fallback)
            } else {
                val candidate = Path.of(value)
                if (candidate.isAbsolute) candidate else root.resolve(candidate)
            }
        return path.normalize()
    }
}

/**
 * Raw YAML-backed configuration container.
 *
 * @property rootDir Optional `root_dir` value; if absent, defaults to the provided root.
 * @property input Optional `input` configuration section.
 * @property output Optional `output` configuration section.
 */
data class RawIndexConfig(
    @param:JsonProperty("root_dir") val rootDir: String? = null,
    @param:JsonProperty("input") val input: RawInput? = null,
    @param:JsonProperty("output") val output: RawOutput? = null,
    @param:JsonProperty("input_storage") val inputStorage: RawStorage? = null,
    @param:JsonProperty("output_storage") val outputStorage: RawStorage? = null,
    @param:JsonProperty("update_output_storage") val updateOutputStorage: RawStorage? = null,
    @param:JsonProperty("extract_claims") val extractClaims: RawClaims? = null,
    val chunking: RawChunking? = null,
    val snapshots: IndexSnapshots? = null,
    @param:JsonProperty("cluster_graph") val clustering: ClusteringConfig? = null,
    @param:JsonProperty("prune_graph") val pruneGraph: FastGraphPruning? = null,
    @param:JsonProperty("extract_graph_nlp") val fastGraph: FastGraphConfig? = null,
    @param:JsonProperty("extract_graph") val extractGraph: RawExtractGraph? = null,
    @param:JsonProperty("summarize_descriptions") val summarizeDescriptions: RawPrompt? = null,
    @param:JsonProperty("community_reports") val communityReports: RawCommunityPrompts? = null,
    @param:JsonProperty("embed_text") val embedText: RawEmbedText? = null,
)

/**
 * Raw input configuration section.
 *
 * @property baseDir Optional `base_dir` override for input resolution.
 * @property storage Optional nested `storage` section.
 */
data class RawInput(
    @param:JsonProperty("file_pattern") val filePattern: String? = null,
    val type: String? = null,
    @param:JsonProperty("base_dir") val baseDir: String? = null,
    @param:JsonProperty("storage") val storage: RawStorage? = null,
)

/**
 * Raw output configuration section.
 *
 * @property baseDir Optional `base_dir` override for output resolution.
 */
data class RawOutput(
    @param:JsonProperty("base_dir") val baseDir: String? = null,
)

/**
 * Raw storage configuration section.
 *
 * @property baseDir Optional `base_dir` override for storage input resolution.
 */
data class RawStorage(
    val type: String = "file",
    @param:JsonProperty("base_dir") val baseDir: String? = null,
)

data class RawClaims(
    val enabled: Boolean = false,
    val prompt: String? = null,
)

data class RawPrompt(
    val prompt: String? = null,
    @param:JsonProperty("max_length") val maxLength: Int? = null,
    @param:JsonProperty("max_input_tokens") val maxInputTokens: Int? = null,
)

data class RawExtractGraph(
    val prompt: String? = null,
    @param:JsonProperty("max_gleanings") val maxGleanings: Int? = null,
    @param:JsonProperty("entity_types") val entityTypes: List<String>? = null,
)

data class RawCommunityPrompts(
    @param:JsonProperty("graph_prompt") val graphPrompt: String? = null,
    @param:JsonProperty("text_prompt") val textPrompt: String? = null,
)

data class RawChunking(
    val type: String = "tokens",
    val size: Int = 1200,
    val overlap: Int = 100,
    @param:JsonProperty("encoding_model") val encodingModel: String = "o200k_base",
)

data class RawEmbedText(
    val names: List<String>? = null,
)
