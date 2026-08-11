package com.example.hrpapp.recording

import android.os.SystemClock
import kotlin.math.abs

object SensorClock {
    fun toEpochNanos(sensorTimestamp: Long): Long {
        val wallNs = System.currentTimeMillis() * 1_000_000L
        val elapsedNs = SystemClock.elapsedRealtimeNanos()
        return when {
            sensorTimestamp > 100_000_000_000_000_000L -> sensorTimestamp // epoch nanoseconds
            sensorTimestamp > 100_000_000_000L &&
                abs(sensorTimestamp - System.currentTimeMillis()) < 7L * 24 * 60 * 60 * 1_000L ->
                sensorTimestamp * 1_000_000L // epoch milliseconds
            else -> wallNs + (sensorTimestamp - elapsedNs) // elapsedRealtime nanoseconds
        }
    }
}
