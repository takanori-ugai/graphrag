package com.microsoft.graphrag

import com.microsoft.graphrag.evaluation.QAExactMatch
import com.microsoft.graphrag.evaluation.QAF1Score
import com.microsoft.graphrag.index.DocumentChunk
import com.microsoft.graphrag.index.EmbedWorkflow
import com.microsoft.graphrag.index.LocalVectorStore
import com.microsoft.graphrag.index.Payload
import com.microsoft.graphrag.index.TextUnit
import com.microsoft.graphrag.index.defaultEmbeddingModel
import com.microsoft.graphrag.query.BasicQueryEngine
import com.microsoft.graphrag.query.JsonAnswerParser
import dev.langchain4j.model.openai.OpenAiStreamingChatModel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.file.Path
import kotlin.system.exitProcess

/**
 * CLI entry point that runs a MuSiQue QA evaluation pipeline: loads samples from a JSONL input,
 * builds an OpenAI streaming chat model and embedding model, answers each question using an
 * in-memory vector store per sample, collects predictions and gold answers, and prints ExactMatch
 * and F1 aggregated scores.
 *
 * The program requires the OPENAI_API_KEY environment variable to be set and exits with an error
 * if it is missing. It will skip samples with no non-blank passages and will print progress
 * periodically.
 *
 * @param args Command-line arguments as passed to the JVM (expects at least `--input <path>` and
 * optional flags such as `--limit`, `--llmName`, `--embeddingName`, and `--topK`).
 */
fun main(args: Array<String>) =
    runBlocking {
        val parsed = MusiqueArgs.parse(args)
        val apiKey = System.getenv("OPENAI_API_KEY")
        if (apiKey.isNullOrBlank()) {
            System.err.println("OPENAI_API_KEY is not set. Please set it to run the evaluation.")
            exitProcess(1)
        }

        val samples = readMusiqueSamples(parsed.inputPath, parsed.limit)
        if (samples.isEmpty()) {
            println("No samples found.")
            return@runBlocking
        }

        val streamingModel =
            OpenAiStreamingChatModel
                .builder()
                .apiKey(apiKey)
                .modelName(parsed.llmName ?: "gpt-4o-mini")
                .build()
        val embeddingModel = defaultEmbeddingModel(apiKey, parsed.embeddingName ?: "text-embedding-3-small")
        val embedder = EmbedWorkflow(embeddingModel)

        val predictions = mutableListOf<String>()
        val goldAnswers = mutableListOf<List<String>>()

        samples.forEachIndexed { index, sample ->
            require(isSafeSampleId(sample.id)) {
                "Sample id contains disallowed path characters: ${sample.id}"
            }
            val docs =
                sample.paragraphs
                    .map { paragraph ->
                        val title = paragraph.title?.trim().orEmpty()
                        if (title.isNotEmpty()) {
                            "$title\n${paragraph.paragraphText}"
                        } else {
                            paragraph.paragraphText
                        }
                    }.filter { it.isNotBlank() }

            if (docs.isEmpty()) {
                println("Skipping sample ${sample.id}: no non-blank passages.")
                predictions.add("")
                val gold =
                    buildList {
                        add(sample.answer)
                        addAll(sample.answerAliases)
                    }.distinct()
                goldAnswers.add(gold)
                return@forEachIndexed
            }

            val chunks =
                docs.mapIndexed { idx, text ->
                    DocumentChunk(
                        id = "chunk-${sample.id}-$idx",
                        sourcePath = "musique-${sample.id}",
                        text = text,
                    )
                }
            val textUnits =
                chunks.map { chunk ->
                    TextUnit(
                        id = chunk.id,
                        chunkId = chunk.id,
                        text = chunk.text,
                        sourcePath = chunk.sourcePath,
                    )
                }
            val textEmbeddings = embedder.embedChunks(chunks)
            val vectorStore =
                LocalVectorStore(
                    path = Path.of("in-memory", sample.id),
                    payloadOverride = Payload(textEmbeddings, emptyList()),
                )

            val answer =
                try {
                    val result =
                        BasicQueryEngine(
                            streamingModel = streamingModel,
                            embeddingModel = embeddingModel,
                            vectorStore = vectorStore,
                            textUnits = textUnits,
                            textEmbeddings = textEmbeddings,
                            topK = parsed.topK,
                        ).answer(
                            question = sample.question,
                            responseType = "Answer with one or a few words only (no sentences).",
                        )
                    val normalized = normalizeModelResponse(result.answer)
                    JsonAnswerParser.parse(normalized).response.trim()
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    System.err.println("Warning: Failed to answer sample ${sample.id}: ${e.message}")
                    ""
                }
            predictions.add(answer)

            val gold =
                buildList {
                    add(sample.answer)
                    addAll(sample.answerAliases)
                }.distinct()
            goldAnswers.add(gold)
            println("Answer: $answer")
            println("Gold: $gold")

            if ((index + 1) % 10 == 0 || index == samples.lastIndex) {
                println("Processed ${index + 1}/${samples.size} samples.")
            }
        }

        val emEvaluator = QAExactMatch()
        val f1Evaluator = QAF1Score()
        val (overallEm, _) =
            emEvaluator.calculateMetricScores(
                goldAnswers = goldAnswers,
                predictedAnswers = predictions,
                aggregationFn = { values -> values.maxOrNull() ?: 0.0 },
            )
        val (overallF1, _) =
            f1Evaluator.calculateMetricScores(
                goldAnswers = goldAnswers,
                predictedAnswers = predictions,
                aggregationFn = { values -> values.maxOrNull() ?: 0.0 },
            )

        println("=== Evaluation ===")
        println("ExactMatch: ${"%.4f".format(overallEm.getValue("ExactMatch"))}")
        println("F1: ${"%.4f".format(overallF1.getValue("F1"))}")
    }

/**
 * Load MuSiQue samples from a JSONL file.
 *
 * Reads the file resolved from [path], ignores blank lines, decodes each remaining line as a
 * `MusiqueSample`, and optionally limits the number of samples returned.
 *
 * @param path Path to the JSONL input file (resolved relative to the current working directory).
 * @param limit Optional maximum number of samples to read; pass `null` to read all samples.
 * @return A list of decoded `MusiqueSample` objects, in the same order as the non-blank lines in the file.
 */
private fun readMusiqueSamples(
    path: String,
    limit: Int?,
): List<MusiqueSample> {
    val json = Json { ignoreUnknownKeys = true }
    val file = resolveMusiqueFile(path, "input")
    return file.useLines { lines ->
        val filtered = lines.filter { it.isNotBlank() }
        val capped = if (limit != null) filtered.take(limit) else filtered
        capped.map { line -> json.decodeFromString(MusiqueSample.serializer(), line) }.toList()
    }
}

/**
 * Resolve a filesystem path to a canonical File inside the current working directory and validate it exists as a regular file.
 *
 * @param path The path to the file to resolve.
 * @param label A human-readable label used in error messages when validation fails.
 * @return The resolved canonical File that is guaranteed to be inside the working directory and to be a file.
 * @throws IllegalArgumentException If the resolved file is outside the working directory or does not exist / is not a file.
 */
private fun resolveMusiqueFile(
    path: String,
    label: String,
): File {
    val baseDir = File(".").canonicalFile
    val file = File(path).canonicalFile
    require(file.toPath().startsWith(baseDir.toPath())) {
        "Refusing to read $label outside working directory: ${file.path}"
    }
    require(file.isFile) {
        "Missing or invalid $label file: ${file.path}"
    }
    return file
}

/**
 * Extracts the primary content from a model-generated response by removing common wrapper formatting.
 *
 * @param raw The raw response text produced by the model.
 * @return The cleaned content: if `raw` contains a fenced code block (```), the inner block content trimmed;
 * otherwise if it contains a JSON-like substring between the first `{` and last `}`, that substring trimmed;
 * otherwise the trimmed original `raw`.
 */
private fun normalizeModelResponse(raw: String): String {
    val trimmed = raw.trim()
    if (trimmed.startsWith("```")) {
        val withoutFenceHeader = trimmed.substringAfter('\n', "")
        val withoutFence = withoutFenceHeader.substringBeforeLast("```", withoutFenceHeader)
        return withoutFence.trim()
    }
    val start = trimmed.indexOf('{')
    val end = trimmed.lastIndexOf('}')
    return if (start >= 0 && end > start) trimmed.substring(start, end + 1).trim() else trimmed
}

/**
 * Validates that a sample identifier is non-blank and contains no path-traversal or path-separator characters.
 *
 * @param sampleId The sample identifier to validate.
 * @return `true` if the identifier is non-blank and does not contain `".."`, `'/'`, or `'\'`, `false` otherwise.
 */
private fun isSafeSampleId(sampleId: String): Boolean {
    if (sampleId.isBlank()) return false
    if (sampleId.contains("..")) return false
    if (sampleId.contains('/')) return false
    if (sampleId.contains('\\')) return false
    return true
}

@Serializable
private data class MusiqueParagraph(
    val idx: Int? = null,
    val title: String? = null,
    @SerialName("paragraph_text")
    val paragraphText: String,
    @SerialName("is_supporting")
    val isSupporting: Boolean? = null,
)

@Serializable
private data class MusiqueSample(
    val id: String,
    val paragraphs: List<MusiqueParagraph>,
    val question: String,
    val answer: String,
    @SerialName("answer_aliases")
    val answerAliases: List<String> = emptyList(),
    val answerable: Boolean? = null,
)

private data class MusiqueArgs(
    val inputPath: String,
    val limit: Int?,
    val llmName: String?,
    val embeddingName: String?,
    val topK: Int,
) {
    companion object {
        /**
         * Parses command-line arguments into a MusiqueArgs instance.
         *
         * Accepts arguments in repeated pairs of the form `--key value`. Recognized keys:
         * - `--input` (required): path to the MuSiQue JSONL input file.
         * - `--limit`: optional integer cap on the number of samples to read.
         * - `--llm_name`: optional LLM model name.
         * - `--embedding_name`: optional embedding model name.
         * - `--top_k`: optional integer for retrieval top-k (defaults to 10).
         *
         * @param args Command-line arguments in `--key value` pairs.
         * @return A configured MusiqueArgs populated from the provided arguments.
         */
        fun parse(args: Array<String>): MusiqueArgs {
            val map = mutableMapOf<String, String>()
            var i = 0
            while (i < args.size) {
                val key = args[i]
                if (!key.startsWith("--") || i + 1 >= args.size) {
                    val message = if (key.startsWith("--")) "Missing value for $key." else "Unexpected argument: $key."
                    usageAndExit(message)
                }
                map[key.removePrefix("--")] = args[i + 1]
                i += 2
            }

            val input = map["input"] ?: usageAndExit("Missing required --input.")
            val limit =
                map["limit"]?.let { raw ->
                    raw.toIntOrNull() ?: usageAndExit("--limit must be an integer, got: $raw")
                }
            val topK =
                map["top_k"]?.let { raw ->
                    val value = raw.toIntOrNull() ?: usageAndExit("--top_k must be an integer, got: $raw")
                    if (value <= 0) {
                        usageAndExit("--top_k must be positive, got: $value")
                    }
                    value
                } ?: 10

            return MusiqueArgs(
                inputPath = input,
                limit = limit,
                llmName = map["llm_name"],
                embeddingName = map["embedding_name"],
                topK = topK,
            )
        }

        /**
         * Prints an optional error message and usage instructions to standard error, then terminates the process.
         *
         * If `reason` is provided it is printed before the usage text. The function always exits the JVM with status code 2.
         *
         * @param reason Optional error message to print before the usage instructions.
         */
        private fun usageAndExit(reason: String? = null): Nothing {
            if (reason != null) {
                System.err.println(reason)
            }
            System.err.println(
                "Usage: --input <musique.jsonl> [--limit <n>] [--llm_name gpt-4o-mini] " +
                    "[--embedding_name text-embedding-3-small] [--top_k 10]\n" +
                    "Note: file paths must resolve within the current working directory.",
            )
            exitProcess(2)
        }
    }
}
