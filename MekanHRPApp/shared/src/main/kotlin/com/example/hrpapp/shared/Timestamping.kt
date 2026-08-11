package com.example.hrpapp.shared

object PolarTimestampExpander {
    const val ECG_RATE_HZ = 130L
    const val SAMPLE_INTERVAL_NS = 1_000_000_000L / ECG_RATE_HZ

    /**
     * Polar PMD frame timestamps denote the last sample. The Polar SDK exposes already-expanded
     * sample timestamps, but using its final timestamp as the frame anchor keeps 130 Hz spacing
     * explicit and prevents assigning one timestamp to the whole callback batch.
     */
    fun expandLastAnchored(lastSampleTimestampNs: Long, sampleCount: Int): LongArray {
        require(sampleCount >= 0)
        return LongArray(sampleCount) { index ->
            lastSampleTimestampNs - (sampleCount - 1L - index) * SAMPLE_INTERVAL_NS
        }
    }
}

fun effectiveRateHz(count: Long, firstTimestampNs: Long, lastTimestampNs: Long): Double {
    if (count < 2 || firstTimestampNs == Long.MIN_VALUE || lastTimestampNs <= firstTimestampNs) {
        return 0.0
    }
    return (count - 1) * 1_000_000_000.0 / (lastTimestampNs - firstTimestampNs)
}

class StreamStatistics(private val expectedRateHz: Double) {
    var count: Long = 0
        private set
    var firstTimestampNs: Long? = null
        private set
    var lastTimestampNs: Long? = null
        private set
    var monotonic = true
        private set
    var gapCount = 0L
        private set

    fun add(timestampNs: Long) {
        val previous = lastTimestampNs
        if (previous != null) {
            if (timestampNs <= previous) monotonic = false
            val expected = 1_000_000_000.0 / expectedRateHz
            if (timestampNs - previous > expected * 2.5) gapCount++
        } else {
            firstTimestampNs = timestampNs
        }
        lastTimestampNs = timestampNs
        count++
    }

    fun effectiveRateHz(): Double {
        val first = firstTimestampNs ?: return 0.0
        val last = lastTimestampNs ?: return 0.0
        return com.example.hrpapp.shared.effectiveRateHz(count, first, last)
    }

    fun rateNearExpected(toleranceFraction: Double = 0.15): Boolean {
        if (count < 2) return false
        val rate = effectiveRateHz()
        return rate in expectedRateHz * (1 - toleranceFraction)..expectedRateHz * (1 + toleranceFraction)
    }
}
