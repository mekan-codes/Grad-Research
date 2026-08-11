package com.example.hrpapp.recording

import android.content.Context
import com.example.hrpapp.shared.ExternalCsvSorter
import com.example.hrpapp.shared.IncrementalCsvWriter
import com.example.hrpapp.shared.SessionProtocol
import java.io.File

class WatchSessionFiles(context: Context, val sessionId: String, private val startNs: Long) {
    val directory = File(context.filesDir, "watch_sessions/$sessionId").apply { mkdirs() }
    private val ppgFile = File(directory, SessionProtocol.PPG_FILE)
    private val rawImuFile = File(directory, ".watch_imu.raw.csv")
    private val ppg = IncrementalCsvWriter(ppgFile, "timestamp_ns,elapsed_ms,ppg_green")
    private val imu = IncrementalCsvWriter(rawImuFile, "timestamp_ns,elapsed_ms,acc_x,acc_y,acc_z")
    private var lastPpgNs = Long.MIN_VALUE
    private val warnings = linkedSetOf<String>()

    @Synchronized
    fun appendPpg(timestampNs: Long, value: Int) {
        val safeTimestamp = if (timestampNs <= lastPpgNs) {
            warnings += "PPG timestamps arrived non-monotonic and were adjusted"
            lastPpgNs + 1L
        } else timestampNs
        lastPpgNs = safeTimestamp
        ppg.append("$safeTimestamp,${(safeTimestamp - startNs) / 1_000_000L},$value")
    }

    @Synchronized
    fun appendImu(timestampNs: Long, x: Int, y: Int, z: Int) {
        imu.append("$timestampNs,${(timestampNs - startNs) / 1_000_000L},$x,$y,$z")
    }

    fun flush() {
        ppg.flush()
        imu.flush()
    }

    fun closeAndFinalize(): FinalizedWatchFiles {
        ppg.close()
        imu.close()
        val finalImu = File(directory, SessionProtocol.IMU_FILE)
        val sort = ExternalCsvSorter.sortByTimestamp(
            rawImuFile,
            finalImu,
            "timestamp_ns,elapsed_ms,acc_x,acc_y,acc_z",
        )
        if (sort.reorderedRows > 0) warnings += "IMU rows reordered before export (${sort.reorderedRows})"
        rawImuFile.delete()
        return FinalizedWatchFiles(
            ppgFile = ppgFile,
            imuFile = finalImu,
            ppgCount = ppg.rowCount,
            imuCount = sort.rows,
            warnings = warnings.toList(),
        )
    }
}

data class FinalizedWatchFiles(
    val ppgFile: File,
    val imuFile: File,
    val ppgCount: Long,
    val imuCount: Long,
    val warnings: List<String>,
    val ppgRateHz: Double = 0.0,
    val imuRateHz: Double = 0.0,
)
