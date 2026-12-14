package com.microsoft.graphrag.index

import java.nio.file.Files
import java.nio.file.Path
import javax.xml.stream.XMLOutputFactory

/** Optional inspection artifacts matching the Python snapshots configuration. */
data class IndexSnapshots(
    val graphml: Boolean = false,
    val embeddings: Boolean = false,
)

internal fun writeGraphml(
    path: Path,
    entities: List<Entity>,
    relationships: List<Relationship>,
) {
    Files.newBufferedWriter(path).use { writer ->
        val xml = XMLOutputFactory.newFactory().createXMLStreamWriter(writer)
        try {
            xml.writeStartDocument("UTF-8", "1.0")
            xml.writeStartElement("graphml")
            xml.writeDefaultNamespace("http://graphml.graphdrawing.org/xmlns")
            xml.writeEmptyElement("key")
            xml.writeAttribute("id", "weight")
            xml.writeAttribute("for", "edge")
            xml.writeAttribute("attr.name", "weight")
            xml.writeAttribute("attr.type", "double")
            xml.writeStartElement("graph")
            xml.writeAttribute("id", "graph")
            xml.writeAttribute("edgedefault", "undirected")
            val names = entities.associate { it.id to it.name }
            names.values.distinct().forEach { name ->
                xml.writeEmptyElement("node")
                xml.writeAttribute("id", name)
            }
            relationships.associateBy { minOf(it.sourceId, it.targetId) to maxOf(it.sourceId, it.targetId) }.values.forEach { edge ->
                xml.writeStartElement("edge")
                xml.writeAttribute("source", names.getValue(edge.sourceId))
                xml.writeAttribute("target", names.getValue(edge.targetId))
                xml.writeStartElement("data")
                xml.writeAttribute("key", "weight")
                xml.writeCharacters((edge.weight ?: 1.0).toString())
                xml.writeEndElement()
                xml.writeEndElement()
            }
            xml.writeEndDocument()
        } finally {
            xml.close()
        }
    }
}
