package com.example.hrpapp.shared

import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.nio.charset.StandardCharsets
import java.util.PriorityQueue

class IncrementalCsvWriter(
    val file: File,
    header: String,
    private val flushEveryRows: Int = 250,
) : Closeable {
    private val output = BufferedWriter(
        OutputStreamWriter(FileOutputStream(file, false), StandardCharsets.UTF_8),
        32 * 1024,
    )
    var rowCount: Long = 0
        private set

    init {
        output.appendLine(header)
        output.flush()
    }

    @Synchronized
    fun append(row: String) {
        output.appendLine(row)
        rowCount++
        if (rowCount % flushEveryRows == 0L) output.flush()
    }

    @Synchronized
    fun flush() = output.flush()

    @Synchronized
    override fun close() {
        output.flush()
        output.close()
    }
}

object ExternalCsvSorter {
    data class Result(val rows: Long, val reorderedRows: Long)

    /** Sorts by the first (timestamp_ns) column using bounded-memory sorted runs. */
    fun sortByTimestamp(
        input: File,
        output: File,
        header: String,
        chunkRows: Int = 8_192,
    ): Result {
        require(chunkRows > 0)
        val parts = mutableListOf<File>()
        var rows = 0L
        var reordered = 0L
        var previousInputTimestamp: Long? = null
        input.bufferedReader(StandardCharsets.UTF_8).use { reader ->
            reader.readLine() // raw file header
            while (true) {
                val chunk = ArrayList<IndexedRow>(chunkRows)
                repeat(chunkRows) {
                    val line = reader.readLine() ?: return@repeat
                    val currentTimestamp = timestamp(line)
                    if (previousInputTimestamp?.let { currentTimestamp < it } == true) reordered++
                    previousInputTimestamp = currentTimestamp
                    chunk += IndexedRow(currentTimestamp, rows++, line)
                }
                if (chunk.isEmpty()) break
                val originalOrder = chunk.map { it.originalIndex }
                chunk.sortWith(compareBy<IndexedRow> { it.timestamp }.thenBy { it.originalIndex })
                reordered += chunk.indices.count { chunk[it].originalIndex != originalOrder[it] }
                val part = File(input.parentFile, ".${input.name}.${parts.size}.sortpart")
                part.bufferedWriter(StandardCharsets.UTF_8).use { writer ->
                    chunk.forEach { writer.appendLine(it.line) }
                }
                parts += part
                if (chunk.size < chunkRows) break
            }
        }

        val cursors = parts.mapIndexedNotNull { index, file ->
            val reader = file.bufferedReader(StandardCharsets.UTF_8)
            reader.readLine()?.let { Cursor(index, reader, it) } ?: run { reader.close(); null }
        }
        val queue = PriorityQueue(compareBy<Cursor> { it.timestamp }.thenBy { it.partIndex })
        queue.addAll(cursors)
        output.bufferedWriter(StandardCharsets.UTF_8).use { writer ->
            writer.appendLine(header)
            while (queue.isNotEmpty()) {
                val cursor = queue.remove()
                writer.appendLine(cursor.line)
                val next = cursor.reader.readLine()
                if (next == null) cursor.reader.close() else {
                    cursor.line = next
                    cursor.timestamp = timestamp(next)
                    queue += cursor
                }
            }
        }
        parts.forEach { it.delete() }
        return Result(rows, reordered)
    }

    private fun timestamp(line: String): Long = line.substringBefore(',').toLong()
    private data class IndexedRow(val timestamp: Long, val originalIndex: Long, val line: String)
    private data class Cursor(
        val partIndex: Int,
        val reader: BufferedReader,
        var line: String,
        var timestamp: Long = timestamp(line),
    )
}

fun csvCell(value: String): String {
    if (value.none { it == ',' || it == '"' || it == '\n' || it == '\r' }) return value
    return "\"${value.replace("\"", "\"\"")}\""
}
