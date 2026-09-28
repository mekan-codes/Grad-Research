package com.researchlogger.phone.polar;

/**
 * Maps Polar's sensor clock to the phone's Unix nanosecond timeline.
 * H10 timestamps can reset to a 2019 value after power loss, so their magnitude
 * alone cannot identify the epoch.
 */
final class PolarTimestampAligner {
    private static final long NEAR_PHONE_CLOCK_NS = 3_600_000_000_000L;
    private static final long CLOCK_JUMP_NS = 5_000_000_000L;
    private long offsetNs = Long.MIN_VALUE;

    void reset() {
        offsetNs = Long.MIN_VALUE;
    }

    /** Anchors the last sample of a received batch; returns true when an offset was set. */
    boolean anchor(long sensorLastNs, long phoneReceiptNs) {
        if (sensorLastNs <= 0L) return false;
        if (offsetNs != Long.MIN_VALUE
                && Math.abs(sensorLastNs + offsetNs - phoneReceiptNs) <= CLOCK_JUMP_NS) {
            return false;
        }
        offsetNs = Math.abs(sensorLastNs - phoneReceiptNs) <= NEAR_PHONE_CLOCK_NS
                ? 0L : phoneReceiptNs - sensorLastNs;
        return true;
    }

    long toPhoneEpochNs(long sensorTimestampNs) {
        if (sensorTimestampNs <= 0L || offsetNs == Long.MIN_VALUE) {
            throw new IllegalStateException("Polar timestamp has no phone clock anchor");
        }
        return sensorTimestampNs + offsetNs;
    }

    boolean usesPhoneReceiptAnchor() {
        return offsetNs != Long.MIN_VALUE && offsetNs != 0L;
    }
}
