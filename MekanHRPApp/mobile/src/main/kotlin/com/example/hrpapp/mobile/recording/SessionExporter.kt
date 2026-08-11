package com.example.hrpapp.mobile.recording

import android.content.Context
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import com.example.hrpapp.shared.SessionProtocol

class SessionExporter(private val context: Context) {
    fun export(sessionId: String, treeUri: Uri): Result<DocumentFile> = runCatching {
        val store = SessionStore(context)
        store.writeMetadata(sessionId)
        val source = store.directory(sessionId)
        require(source.isDirectory) { "Session not found" }
        val tree = requireNotNull(DocumentFile.fromTreeUri(context, treeUri)) { "Invalid export folder" }
        val destination = tree.findFile(sessionId) ?: requireNotNull(tree.createDirectory(sessionId))
        SessionProtocol.FINAL_FILES.forEach { name ->
            val input = source.resolve(name)
            require(input.isFile) { "$name is missing" }
            destination.findFile(name)?.delete()
            val output = requireNotNull(destination.createFile(mimeType(name), name)) { "Cannot create $name" }
            context.contentResolver.openOutputStream(output.uri, "w").use { stream ->
                requireNotNull(stream)
                input.inputStream().buffered().use { it.copyTo(stream) }
            }
        }
        destination
    }

    private fun mimeType(name: String) = if (name.endsWith(".json")) "application/json" else "text/csv"
}
