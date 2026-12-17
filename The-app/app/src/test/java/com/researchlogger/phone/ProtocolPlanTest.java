package com.researchlogger.phone;

import com.researchlogger.protocol.ProtocolPlan;
import org.junit.Test;
import static org.junit.Assert.*;

public class ProtocolPlanTest {
    @Test public void changesAtEachFiveMinuteBoundary() {
        String[] labels = {"REST_1", "WRIST_MOTION", "TYPING", "WALK", "BRISK_WALK", "RECOVERY"};
        for (int i = 0; i < labels.length; i++) {
            long boundary = i * 300_000L;
            assertEquals(i, ProtocolPlan.stage(boundary));
            assertEquals(labels[i], ProtocolPlan.marker(ProtocolPlan.stage(boundary)));
            assertEquals(300_000L, ProtocolPlan.remaining(boundary));
            assertEquals(i, ProtocolPlan.stage(boundary + 299_999L));
            assertEquals(1L, ProtocolPlan.remaining(boundary + 299_999L));
        }
    }
    @Test public void completesAtThirtyMinutesAndNeverStartsAnotherActivity() {
        assertEquals(5, ProtocolPlan.stage(1_799_999L));
        assertEquals(6, ProtocolPlan.stage(1_800_000L));
        assertEquals(6, ProtocolPlan.stage(Long.MAX_VALUE));
        assertEquals(0, ProtocolPlan.remaining(1_800_000L));
        assertEquals("Protocol complete", ProtocolPlan.title(6));
        assertEquals(0, ProtocolPlan.stage(-1));
    }
    @Test public void countDownDoesNotShowZeroBeforeTheBoundary() {
        assertEquals("00:01", ProtocolPlan.clock(1));
        assertEquals("05:00", ProtocolPlan.clock(300_000L));
        assertEquals("00:00", ProtocolPlan.clock(0));
    }
}
