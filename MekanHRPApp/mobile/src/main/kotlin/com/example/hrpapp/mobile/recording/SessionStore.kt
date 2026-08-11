package com.example.hrpapp.mobile.recording

import android.content.Context
import android.os.Build
import android.os.StatFs
import com.example.hrpapp.shared.IncrementalCsvWriter
import com.example.hrpapp.shared.SessionProtocol
import com.example.hrpapp.shared.StreamStatistics
import com.example.hrpapp.shared.csvCell
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.time.Instant

class SessionStore(private val context: Context) {
    private val prefs = context.getSharedPreferences("hrp_sessions", Context.MODE_PRIVATE)
    private var sessionId: String? = null
    private var startNs = 0L
    private var ecgWriter: IncrementalCsvWriter? = null
    private var eventsWriter: IncrementalCsvWriter? = null

    @Synchronized
    fun start(id: String, startEpochNs: Long, polarDeviceId: String) {
        check(sessionId == null)
        sessionId = id
        startNs = startEpochNs
        val directory = directory(id).apply { mkdirs() }
        IncrementalCsvWriter(File(directory, SessionProtocol.PPG_FILE), "timestamp_ns,elapsed_ms,ppg_green").close()
        IncrementalCsvWriter(File(directory, SessionProtocol.IMU_FILE), "timestamp_ns,elapsed_ms,acc_x,acc_y,acc_z").close()
        ecgWriter = IncrementalCsvWriter(File(directory, SessionProtocol.ECG_FILE), "timestamp_ns,elapsed_ms,ecg_uv")
        eventsWriter = IncrementalCsvWriter(File(directory, SessionProtocol.EVENTS_FILE), "timestamp_ns,elapsed_ms,event,label")
        prefs.edit()
            .putString("latest_session", id)
            .putString("active_session", id)
            .putLong("$id.start_ns", startEpochNs)
            .putString("$id.start_utc", Instant.ofEpochMilli(startEpochNs / 1_000_000L).toString())
            .putString("$id.polar_id", polarDeviceId)
            .putStringSet("$id.warnings", emptySet())
            .apply()
        val available = StatFs(directory.absolutePath).availableBytes
        if (available < 100L * 1024 * 1024) addWarning(id, "Low storage at session start: $available bytes available")
        event("start_recording", "")
        writeMetadata(id)
    }

    @Synchronized
    fun appendEcg(timestampNs: Long, rawMicrovolts: Int) {
        if (sessionId == null) return
        ecgWriter?.append("$timestampNs,${(timestampNs - startNs) / 1_000_000L},$rawMicrovolts")
    }

    @Synchronized
    fun event(event: String, label: String): Boolean {
        val writer = eventsWriter ?: return false
        val nowNs = System.currentTimeMillis() * 1_000_000L
        writer.append("$nowNs,${(nowNs - startNs) / 1_000_000L},${csvCell(event)},${csvCell(label)}")
        writer.flush()
        return true
    }

    @Synchronized
    fun stop(extraWarnings: Collection<String> = emptyList()): String? {
        val id = sessionId ?: return null
        event("stop_recording", "")
        val finalEcgCount = ecgWriter?.rowCount ?: 0L
        ecgWriter?.close()
        eventsWriter?.close()
        ecgWriter = null
        eventsWriter = null
        extraWarnings.forEach { addWarning(id, it) }
        prefs.edit()
            .remove("active_session")
            .putString("$id.stop_utc", Instant.now().toString())
            .putLong("$id.ecg_count", finalEcgCount)
            .apply()
        sessionId = null
        writeMetadata(id)
        return id
    }

    fun activeSessionId(): String? = sessionId ?: prefs.getString("active_session", null)
    fun latestSessionId(): String? = prefs.getString("latest_session", null)
    fun directory(id: String): File = File(context.filesDir, "sessions/$id")

    @Synchronized
    fun addWarning(id: String, warning: String) {
        val warnings = prefs.getStringSet("$id.warnings", emptySet()).orEmpty().toMutableSet()
        warnings += warning
        prefs.edit().putStringSet("$id.warnings", warnings).apply()
    }

    fun updateWatchInfo(id: String, model: String?, ppgCount: Long, imuCount: Long, warnings: Collection<String>) {
        val edit = prefs.edit().putLong("$id.ppg_count", ppgCount).putLong("$id.imu_count", imuCount)
        if (!model.isNullOrBlank()) edit.putString("$id.watch_model", model)
        edit.apply()
        warnings.filter { it.isNotBlank() }.forEach { addWarning(id, it) }
    }

    fun updatePolarDeviceId(id: String, polarDeviceId: String) {
        prefs.edit().putString("$id.polar_id", polarDeviceId).apply()
    }

    @Synchronized
    fun installWatchFile(id: String, name: String, temporary: File) {
        require(name == SessionProtocol.PPG_FILE || name == SessionProtocol.IMU_FILE)
        val destination = File(directory(id).apply { mkdirs() }, name)
        if (destination.exists()) destination.delete()
        check(temporary.renameTo(destination)) { "Cannot install $name" }
        writeMetadata(id)
    }

    @Synchronized
    fun writeMetadata(id: String) {
        val directory = directory(id)
        if (!directory.isDirectory) return
        val warnings = prefs.getStringSet("$id.warnings", emptySet()).orEmpty().toMutableSet()
        val ppg = inspect(File(directory, SessionProtocol.PPG_FILE), 25.0)
        val imu = inspect(File(directory, SessionProtocol.IMU_FILE), 25.0)
        val ecg = inspect(File(directory, SessionProtocol.ECG_FILE), 130.0)
        validate("PPG", ppg.stats, warnings)
        validate("IMU", imu.stats, warnings)
        validate("ECG", ecg.stats, warnings)
        if (ppg.stats.count > 0 && ppg.nonZeroValues == 0L) {
            warnings += "All green PPG values are zero"
        }
        val metadata = JSONObject()
            .put("session_id", id)
            .put("start_time_utc", prefs.getString("$id.start_utc", ""))
            .put("stop_time_utc", prefs.getString("$id.stop_utc", null) ?: JSONObject.NULL)
            .put("watch_model", prefs.getString("$id.watch_model", "unknown"))
            .put("phone_model", "${Build.MANUFACTURER} ${Build.MODEL}".trim())
            .put("polar_device_id", prefs.getString("$id.polar_id", ""))
            .put("ppg_channel", "green")
            .put("ppg_sampling_rate_hz", 25)
            .put("imu_source", "Samsung Health Sensor SDK ACCELEROMETER_CONTINUOUS")
            .put("imu_sampling_rate_hz", 25)
            .put("imu_unit", "raw_sensor_counts")
            .put("imu_to_m_s2", "9.81 / (16383.75 / 4.0) * raw_value")
            .put("ecg_source", "Polar H10")
            .put("ecg_sampling_rate_hz", 130)
            .put("ecg_unit", "microvolts")
            .put("timestamp_unit", "nanoseconds")
            .put("warnings", JSONArray(warnings.sorted()))
        File(directory, SessionProtocol.METADATA_FILE).writeText(metadata.toString(2), Charsets.UTF_8)
    }

    private fun inspect(file: File, rate: Double): Inspection {
        val stats = StreamStatistics(rate)
        var nonZeroValues = 0L
        if (!file.isFile) return Inspection(stats, nonZeroValues)
        file.useLines { lines ->
            lines.drop(1).forEach { line ->
                val columns = line.split(',', limit = 4)
                columns.firstOrNull()?.toLongOrNull()?.let(stats::add)
                if (columns.getOrNull(2)?.toDoubleOrNull()?.let { it != 0.0 } == true) nonZeroValues++
            }
        }
        return Inspection(stats, nonZeroValues)
    }

    private fun validate(name: String, stats: StreamStatistics, warnings: MutableSet<String>) {
        if (stats.count == 0L) warnings += "$name sample count is zero"
        if (stats.count > 1 && !stats.rateNearExpected()) {
            warnings += "$name effective rate out of range: ${"%.3f".format(stats.effectiveRateHz())} Hz"
        }
        if (!stats.monotonic) warnings += "$name timestamps are not monotonic"
        if (stats.gapCount > 0) warnings += "$name gaps detected: ${stats.gapCount}"
    }

    private data class Inspection(val stats: StreamStatistics, val nonZeroValues: Long)
}
