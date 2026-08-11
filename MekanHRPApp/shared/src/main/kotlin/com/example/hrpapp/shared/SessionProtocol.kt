package com.example.hrpapp.shared

object SessionProtocol {
    const val START_PATH = "/hrp/v1/start"
    const val STOP_PATH = "/hrp/v1/stop"
    const val STATUS_PATH = "/hrp/v1/status"
    const val STATUS_DATA_PATH = "/hrp/v1/status_latest"
    const val ACK_PATH = "/hrp/v1/file_ack"
    const val ACK_PREFIX = "/hrp/v1/ack"
    const val CONTROL_PATH = "/hrp/v1/control"
    const val FILE_PREFIX = "/hrp/v1/file"

    const val PPG_FILE = "watch_ppg.csv"
    const val IMU_FILE = "watch_imu.csv"
    const val ECG_FILE = "polar_ecg.csv"
    const val EVENTS_FILE = "events.csv"
    const val METADATA_FILE = "metadata.json"
    val FINAL_FILES = listOf(METADATA_FILE, PPG_FILE, IMU_FILE, ECG_FILE, EVENTS_FILE)
}

data class StartCommand(
    val sessionId: String,
    val sessionStartEpochNs: Long,
)

fun StartCommand.encode(): ByteArray = "$sessionId|$sessionStartEpochNs".toByteArray(Charsets.UTF_8)

fun decodeStartCommand(bytes: ByteArray): StartCommand? {
    val parts = bytes.toString(Charsets.UTF_8).split('|')
    if (parts.size != 2 || parts[0].isBlank()) return null
    return parts[1].toLongOrNull()?.let { StartCommand(parts[0], it) }
}
