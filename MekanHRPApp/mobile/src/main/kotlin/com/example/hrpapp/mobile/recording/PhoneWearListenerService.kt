package com.example.hrpapp.mobile.recording

import android.content.Intent
import com.example.hrpapp.shared.SessionProtocol
import com.google.android.gms.wearable.DataEvent
import com.google.android.gms.wearable.DataEventBuffer
import com.google.android.gms.wearable.DataMapItem
import com.google.android.gms.wearable.MessageEvent
import com.google.android.gms.wearable.PutDataMapRequest
import com.google.android.gms.wearable.Wearable
import com.google.android.gms.wearable.WearableListenerService
import org.json.JSONObject
import java.io.File

class PhoneWearListenerService : WearableListenerService() {
    override fun onMessageReceived(event: MessageEvent) {
        if (event.path != SessionProtocol.STATUS_PATH) return
        handleStatus(event.data.toString(Charsets.UTF_8))
    }

    private fun handleStatus(payloadJson: String) {
        val json = runCatching { JSONObject(payloadJson) }.getOrNull() ?: return
        val prefs = getSharedPreferences("hrp_ui", MODE_PRIVATE)
        val sessionId = json.optString("session_id").takeIf { it.isNotBlank() && it != "null" }
        val state = json.optString("state", "unknown")
        prefs.edit()
            .putString("watch_state", state)
            .putString("watch_detail", json.optString("detail", ""))
            .putLong("ppg_count", json.optLong("ppg_count"))
            .putLong("imu_count", json.optLong("imu_count"))
            .putFloat("ppg_rate_hz", json.optDouble("ppg_rate_hz", 0.0).toFloat())
            .putFloat("imu_rate_hz", json.optDouble("imu_rate_hz", 0.0).toFloat())
            .putLong("watch_status_received_ms", System.currentTimeMillis())
            .apply()
        if (sessionId != null) {
            val detail = json.optString("detail")
            val warnings = json.optJSONArray("warnings")?.let { array ->
                buildList { for (index in 0 until array.length()) add(array.optString(index)) }
            }.orEmpty().filter { it.isNotBlank() }
            SessionStore(this).updateWatchInfo(
                id = sessionId,
                model = json.optString("watch_model"),
                ppgCount = json.optLong("ppg_count"),
                imuCount = json.optLong("imu_count"),
                warnings = warnings + listOfNotNull(detail.takeIf { state == "error" }),
            )
            if (state == "stopped") {
                startService(
                    Intent(this, PhoneRecordingService::class.java).apply {
                        action = PhoneRecordingService.ACTION_WATCH_STOPPED
                        putExtra(PhoneRecordingService.EXTRA_SESSION_ID, sessionId)
                    },
                )
            }
        }
    }

    override fun onDataChanged(events: DataEventBuffer) {
        events.filter { it.type == DataEvent.TYPE_CHANGED }.forEach { event ->
            val path = event.dataItem.uri.path ?: return@forEach
            if (path == SessionProtocol.STATUS_DATA_PATH) {
                val statusMap = DataMapItem.fromDataItem(event.dataItem).dataMap
                statusMap.getString("payload_json")?.let(::handleStatus)
                return@forEach
            }
            if (!path.startsWith(SessionProtocol.FILE_PREFIX)) return@forEach
            val map = DataMapItem.fromDataItem(event.dataItem).dataMap
            val sessionId = map.getString("session_id") ?: return@forEach
            val fileName = map.getString("file_name") ?: return@forEach
            if (fileName != SessionProtocol.PPG_FILE && fileName != SessionProtocol.IMU_FILE) return@forEach
            val asset = map.getAsset("file") ?: return@forEach
            Wearable.getDataClient(this).getFdForAsset(asset).addOnSuccessListener { response ->
                Thread {
                    val store = SessionStore(this)
                    val temporary = File(store.directory(sessionId).apply { mkdirs() }, ".$fileName.receiving")
                    runCatching {
                        response.inputStream.use { input ->
                            temporary.outputStream().buffered().use { output -> input.copyTo(output) }
                        }
                        store.installWatchFile(sessionId, fileName, temporary)
                        acknowledge(sessionId, fileName)
                    }.onFailure {
                        temporary.delete()
                        store.addWarning(sessionId, "Failed receiving $fileName: ${it.message}")
                        store.writeMetadata(sessionId)
                    }
                }.start()
            }
        }
    }

    private fun acknowledge(sessionId: String, fileName: String) {
        val bytes = "$sessionId|$fileName".toByteArray()
        val nodeClient = Wearable.getNodeClient(this)
        val messageClient = Wearable.getMessageClient(this)
        nodeClient.connectedNodes.addOnSuccessListener { nodes ->
            nodes.forEach { node -> messageClient.sendMessage(node.id, SessionProtocol.ACK_PATH, bytes) }
        }
        val request = PutDataMapRequest.create("${SessionProtocol.ACK_PREFIX}/$sessionId/$fileName").apply {
            dataMap.putString("session_id", sessionId)
            dataMap.putString("file_name", fileName)
            dataMap.putLong("nonce", System.currentTimeMillis())
        }.asPutDataRequest().setUrgent()
        Wearable.getDataClient(this).putDataItem(request)
    }
}
