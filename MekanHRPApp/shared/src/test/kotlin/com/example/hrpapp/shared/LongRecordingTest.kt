package com.example.hrpapp.shared

import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class LongRecordingTest {
    @Test
    fun `effective rate uses sample timestamps instead of session start delay`() {
        val firstSampleNs = 5_000_000_000L
        val lastSampleNs = firstSampleNs + 20_000_000_000L

        assertEquals(25.0, effectiveRateHz(501, firstSampleNs, lastSampleNs), 0.000_001)
    }

    @Test
    fun `streaming writer continues beyond 185000 samples`() {
        val directory = Files.createTempDirectory("hrp-over-185k-test").toFile()
        val file = directory.resolve("ecg.csv")
        IncrementalCsvWriter(file, "timestamp_ns,elapsed_ms,ecg_uv").use { writer ->
            repeat(200_000) { index ->
                writer.append("$index,$index,-42")
            }
            assertEquals(200_000L, writer.rowCount)
        }
        val persistedRows = file.useLines { lines -> lines.drop(1).count() }
        assertEquals(200_000, persistedRows)
    }

    @Test
    fun `one hour equivalent counts and timestamps remain valid with streaming writes`() {
        val directory = Files.createTempDirectory("hrp-long-test").toFile()
        val ppgFile = directory.resolve("ppg.csv")
        val ecgFile = directory.resolve("ecg.csv")
        val start = 1_800_000_000_000_000_000L
        val ppg = StreamStatistics(25.0)
        val ecg = StreamStatistics(130.0)

        IncrementalCsvWriter(ppgFile, "timestamp_ns,elapsed_ms,ppg_green").use { writer ->
            repeat(90_000) { index ->
                val timestamp = start + index * 40_000_000L
                ppg.add(timestamp)
                writer.append("$timestamp,${(timestamp - start) / 1_000_000},123")
            }
        }
        IncrementalCsvWriter(ecgFile, "timestamp_ns,elapsed_ms,ecg_uv").use { writer ->
            repeat(3_600) { second ->
                val batchLast = start + second * 1_000_000_000L + 129 * PolarTimestampExpander.SAMPLE_INTERVAL_NS
                PolarTimestampExpander.expandLastAnchored(batchLast, 130).forEach { timestamp ->
                    ecg.add(timestamp)
                    writer.append("$timestamp,${(timestamp - start) / 1_000_000},-42")
                }
            }
        }

        assertEquals(90_000, ppg.count)
        assertEquals(468_000, ecg.count)
        assertTrue(ppg.monotonic)
        assertTrue(ecg.monotonic)
        assertTrue(ppg.rateNearExpected())
        assertTrue(ecg.rateNearExpected())
    }

    @Test
    fun `external IMU sort preserves every raw row`() {
        val directory = Files.createTempDirectory("hrp-sort-test").toFile()
        val raw = directory.resolve("imu.raw.csv")
        val sorted = directory.resolve("watch_imu.csv")
        IncrementalCsvWriter(raw, "timestamp_ns,elapsed_ms,acc_x,acc_y,acc_z").use { writer ->
            repeat(90_000) { index ->
                val timestamp = 2_000_000_000L + (89_999 - index) * 40_000_000L
                writer.append("$timestamp,$index,$index,${-index},0")
            }
        }
        val result = ExternalCsvSorter.sortByTimestamp(
            raw,
            sorted,
            "timestamp_ns,elapsed_ms,acc_x,acc_y,acc_z",
            chunkRows = 2_048,
        )
        val timestamps = sorted.useLines { lines -> lines.drop(1).map { it.substringBefore(',').toLong() }.toList() }
        assertEquals(90_000, result.rows)
        assertEquals(90_000, timestamps.size)
        assertTrue(timestamps.zipWithNext().all { (a, b) -> a < b })
    }
}
