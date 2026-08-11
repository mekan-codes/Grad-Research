package com.example.hrpapp.recording

import android.content.Context
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.os.Build
import com.example.hrpapp.shared.SessionProtocol
import com.google.android.gms.wearable.Asset
import com.google.android.gms.wearable.PutDataMapRequest
import com.google.android.gms.wearable.PutDataRequest
import com.google.android.gms.wearable.Wearable
import org.json.JSONObject
import org.json.JSONArray
import java.io.File

class WearDataSender(context: Context) {
    private val appContext = context.applicationContext
    private val messageClient = Wearable.getMessageClient(appContext)
    private val nodeClient = Wearable.getNodeClient(appContext)
    private val dataClient = Wearable.getDataClient(appContext)

    fun status(
        state: String,
        detail: String,
        sessionId: String?,
        ppgCount: Long,
        imuCount: Long,
        startNs: Long?,
        warnings: List<String> = emptyList(),
        ppgRateHz: Double = 0.0,
        imuRateHz: Double = 0.0,
    ) {
        val payloadJson = JSONObject()
            .put("state", state)
            .put("detail", detail)
            .put("session_id", sessionId ?: JSONObject.NULL)
            .put("ppg_count", ppgCount)
            .put("imu_count", imuCount)
            .put("ppg_rate_hz", ppgRateHz)
            .put("imu_rate_hz", imuRateHz)
            .put("start_ns", startNs ?: JSONObject.NULL)
            .put("watch_model", "${Build.MANUFACTURER} ${Build.MODEL}".trim())
            .put("warnings", JSONArray(warnings))
            .toString()
        val payload = payloadJson.toByteArray()
        nodeClient.connectedNodes.addOnSuccessListener { nodes ->
            nodes.forEach { node -> messageClient.sendMessage(node.id, SessionProtocol.STATUS_PATH, payload) }
        }
        val durableStatus = PutDataMapRequest.create(SessionProtocol.STATUS_DATA_PATH).apply {
            dataMap.putString("payload_json", payloadJson)
            dataMap.putLong("nonce", System.currentTimeMillis())
        }.asPutDataRequest().setUrgent()
        dataClient.putDataItem(durableStatus)
    }

    fun sendFinalFiles(
        sessionId: String,
        files: FinalizedWatchFiles,
        onComplete: (Boolean) -> Unit,
    ) {
        sendFile(sessionId, files.ppgFile) { ppgQueued ->
            sendFile(sessionId, files.imuFile) { imuQueued ->
                onComplete(ppgQueued && imuQueued)
            }
        }
    }

    private fun sendFile(sessionId: String, file: File, onComplete: (Boolean) -> Unit) {
        val descriptor = runCatching {
            ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
        }.getOrElse {
            onComplete(false)
            return
        }
        val path = "${SessionProtocol.FILE_PREFIX}/$sessionId/${file.name}"
        val request = PutDataMapRequest.create(path).apply {
            dataMap.putString("session_id", sessionId)
            dataMap.putString("file_name", file.name)
            dataMap.putLong("byte_count", file.length())
            dataMap.putAsset("file", Asset.createFromFd(descriptor))
        }.asPutDataRequest().setUrgent()
        dataClient.putDataItem(request).addOnCompleteListener { task ->
            descriptor.close()
            onComplete(task.isSuccessful)
        }
    }

    fun acknowledgeCleanup(sessionId: String, fileName: String) {
        val uri = Uri.Builder()
            .scheme(PutDataRequest.WEAR_URI_SCHEME)
            .path("${SessionProtocol.FILE_PREFIX}/$sessionId/$fileName")
            .build()
        dataClient.deleteDataItems(uri)
        val prefs = appContext.getSharedPreferences("watch_file_ack", Context.MODE_PRIVATE)
        prefs.edit().putBoolean("$sessionId/$fileName", true).apply()
        if (
            prefs.getBoolean("$sessionId/${SessionProtocol.PPG_FILE}", false) &&
            prefs.getBoolean("$sessionId/${SessionProtocol.IMU_FILE}", false)
        ) {
            File(appContext.filesDir, "watch_sessions/$sessionId").deleteRecursively()
            prefs.edit()
                .remove("$sessionId/${SessionProtocol.PPG_FILE}")
                .remove("$sessionId/${SessionProtocol.IMU_FILE}")
                .apply()
        }
    }
}
