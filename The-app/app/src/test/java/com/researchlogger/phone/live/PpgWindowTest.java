package com.researchlogger.phone.live;

import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;

public final class PpgWindowTest {
    private static final long STEP = 40_000_000L;
    private static final long ORIGIN = 1_800_000_000_000_000_000L;

    @Test public void matchesScipyPreprocessing() {
        PpgWindow window = new PpgWindow();
        for (int i = 0; i < PpgWindow.SIZE; i++) addPulse(window, i);
        float[] prepared = window.prepare();
        assertNotNull(prepared);
        int[] indices = {0, 1, 17, 98, 350, 500, 749};
        float[] scipy = {.49068087f, .32742482f, .63693553f, .48273146f, .7779222f, .48094136f, .57576394f};
        for (int i = 0; i < indices.length; i++) assertEquals(scipy[i], prepared[indices[i]], .000001f);
    }

    @Test public void rejectsZerosGapsAndOldPacketsAndRecovers() {
        PpgWindow window = new PpgWindow();
        for (int i = 0; i < 749; i++) addPulse(window, i);
        assertNull(window.prepare());
        addPulse(window, 749);
        assertNotNull(window.prepare());
        assertFalse(window.add(ORIGIN + 720 * STEP, 0));
        assertNotNull(window.prepare());
        window.add(ORIGIN + 750 * STEP, 0);
        assertNull(window.prepare());
        for (int i = 751; i <= 1500; i++) addPulse(window, i);
        assertNotNull(window.prepare());
        addPulse(window, 1510);
        assertNull(window.prepare());
    }

    @Test public void rejectsFlatSignal() {
        PpgWindow window = new PpgWindow();
        for (int i = 0; i < PpgWindow.SIZE; i++) window.add(ORIGIN + i * STEP, 2_000_000);
        assertNull(window.prepare());
    }

    private static void addPulse(PpgWindow window, int i) {
        double t = i / 25.;
        int value = 2_000_000 + (int) Math.round(3000 * Math.sin(2 * Math.PI * 1.4 * t)
                + 120 * Math.cos(2 * Math.PI * 3.2 * t));
        window.add(ORIGIN + i * STEP, value);
    }
}
