package com.researchlogger.phone.polar;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

public final class PolarTimestampAlignerTest {
    @Test
    public void anchorsResetH10ClockAndPreservesSampleSpacing() {
        PolarTimestampAligner aligner = new PolarTimestampAligner();
        long phoneNs = 1_790_564_774_500_000_000L;
        long polarNs = 599_616_077_208_027_008L;

        assertTrue(aligner.anchor(polarNs, phoneNs));
        assertTrue(aligner.usesPhoneReceiptAnchor());
        assertEquals(phoneNs, aligner.toPhoneEpochNs(polarNs));
        assertEquals(phoneNs - 7_692_307L,
                aligner.toPhoneEpochNs(polarNs - 7_692_307L));
        assertFalse(aligner.anchor(polarNs + 1_000_000_000L, phoneNs + 1_000_000_000L));
    }

    @Test
    public void acceptsAlreadyUnixTimestampsAndReanchorsOnSensorReset() {
        PolarTimestampAligner aligner = new PolarTimestampAligner();
        long phoneNs = 1_790_564_774_500_000_000L;
        assertTrue(aligner.anchor(phoneNs - 100_000_000L, phoneNs));
        assertFalse(aligner.usesPhoneReceiptAnchor());
        assertEquals(phoneNs - 100_000_000L,
                aligner.toPhoneEpochNs(phoneNs - 100_000_000L));
        assertTrue(aligner.anchor(599_616_000_000_000_000L, phoneNs + 1_000_000_000L));
        assertTrue(aligner.usesPhoneReceiptAnchor());
    }
}
