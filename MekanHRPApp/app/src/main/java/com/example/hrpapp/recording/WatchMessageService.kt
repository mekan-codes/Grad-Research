package com.example.hrpapp.recording

import android.content.Intent
import androidx.core.content.ContextCompat
import com.example.hrpapp.shared.SessionProtocol
import com.example.hrpapp.shared.decodeStartCommand
import com.google.android.gms.wearable.MessageEvent
import com.google.android.gms.wearable.DataEvent
import com.google.android.gms.wearable.DataEventBuffer
import com.google.android.gms.wearable.DataMapItem
import com.google.android.gms.wearable.WearableListenerService

class WatchMessageService : WearableListenerService() {
    override fun onMessageReceived(event: MessageEvent) {
        when (event.path) {
            SessionProtocol.START_PATH -> {
                val command = decodeStartCommand(event.data) ?: return
                val intent = Intent(this, WatchRecordingService::class.java).apply {
                    action = WatchRecordingService.ACTION_START
                    putExtra(WatchRecordingService.EXTRA_SESSION_ID, command.sessionId)
                    putExtra(WatchRecordingService.EXTRA_START_NS, command.sessionStartEpochNs)
                }
                ContextCompat.startForegroundService(this, intent)
            }
            SessionProtocol.STOP_PATH -> startService(
                Intent(this, WatchRecordingService::class.java).apply {
                    action = WatchRecordingService.ACTION_STOP
                    putExtra(
                        WatchRecordingService.EXTRA_SESSION_ID,
                        event.data.toString(Charsets.UTF_8),
                    )
                },
            )
            SessionProtocol.ACK_PATH -> {
                val parts = event.data.toString(Charsets.UTF_8).split('|')
                if (parts.size == 2) WearDataSender(this).acknowledgeCleanup(parts[0], parts[1])
            }
        }
    }

    override fun onDataChanged(events: DataEventBuffer) {
        events.filter { it.type == DataEvent.TYPE_CHANGED }.forEach { event ->
            val path = event.dataItem.uri.path ?: return@forEach
            val map = DataMapItem.fromDataItem(event.dataItem).dataMap
            when {
                path == SessionProtocol.CONTROL_PATH -> {
                    when (map.getString("action")) {
                        "start" -> handleStart(
                            map.getString("session_id") ?: return@forEach,
                            map.getLong("start_ns"),
                        )
                        "stop" -> startService(
                            Intent(this, WatchRecordingService::class.java).apply {
                                action = WatchRecordingService.ACTION_STOP
                                putExtra(
                                    WatchRecordingService.EXTRA_SESSION_ID,
                                    map.getString("session_id"),
                                )
                            },
                        )
                    }
                }
                path.startsWith(SessionProtocol.ACK_PREFIX) -> {
                    val sessionId = map.getString("session_id") ?: return@forEach
                    val fileName = map.getString("file_name") ?: return@forEach
                    WearDataSender(this).acknowledgeCleanup(sessionId, fileName)
                    com.google.android.gms.wearable.Wearable.getDataClient(this)
                        .deleteDataItems(event.dataItem.uri)
                }
            }
        }
    }

    private fun handleStart(sessionId: String, startNs: Long) {
        ContextCompat.startForegroundService(
            this,
            Intent(this, WatchRecordingService::class.java).apply {
                action = WatchRecordingService.ACTION_START
                putExtra(WatchRecordingService.EXTRA_SESSION_ID, sessionId)
                putExtra(WatchRecordingService.EXTRA_START_NS, startNs)
            },
        )
    }
}
