package com.microsoft.graphrag.index

import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardCopyOption.REPLACE_EXISTING
import java.nio.file.StandardOpenOption.CREATE
import java.nio.file.StandardOpenOption.WRITE

private const val ACTIVE_INDEX = ".active-index"
private const val VERSIONS = ".versions"

/** Resolve one immutable generation for the lifetime of a query. Legacy indexes are rooted directly at [output]. */
internal fun activeIndexDirectory(output: Path): Path {
    val pointer = output.resolve(ACTIVE_INDEX)
    if (!Files.exists(pointer)) return output
    val generation = Files.readString(pointer).trim()
    require(Regex("[A-Za-z0-9_-]+").matches(generation)) { "Invalid index generation in $pointer." }
    val directory = output.resolve(VERSIONS).resolve(generation)
    require(Files.isDirectory(directory)) { "Published index is missing: $directory" }
    return directory
}

internal fun openIndexLock(output: Path): FileChannel {
    Files.createDirectories(output)
    return FileChannel.open(output.resolve(".index.lock"), CREATE, WRITE)
}

internal fun createIndexGeneration(output: Path): Path =
    Files.createTempDirectory(Files.createDirectories(output.resolve(VERSIONS)), "index-")

internal fun publishIndex(
    output: Path,
    generation: Path,
) {
    val pointer = Files.createTempFile(output, ".active-index-", ".tmp")
    try {
        Files.writeString(pointer, generation.fileName.toString() + "\n")
        Files.move(pointer, output.resolve(ACTIVE_INDEX), ATOMIC_MOVE, REPLACE_EXISTING)
    } finally {
        Files.deleteIfExists(pointer)
    }
}
