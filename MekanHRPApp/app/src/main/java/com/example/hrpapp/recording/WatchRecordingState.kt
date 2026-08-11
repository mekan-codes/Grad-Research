package com.example.hrpapp.recording

import java.util.concurrent.CopyOnWriteArraySet

object WatchRecordingState {
    val listeners = CopyOnWriteArraySet<(String) -> Unit>()
    @Volatile private var current = "Phone connection을 기다리는 중"

    fun status(): String = current

    fun update(value: String) {
        current = value
        listeners.forEach { it(value) }
    }
}
