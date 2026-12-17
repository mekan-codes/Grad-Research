package com.researchlogger.phone.live;

import java.util.ArrayDeque;

final class PpgWindow {
    static final int SIZE = 750;
    static final long SECOND_NS = 1_000_000_000L;
    private static final long SAMPLE_NS = 40_000_000L;
    private static final long MAX_GAP_NS = 200_000_000L;
    private static final long WINDOW_NS = SIZE * SAMPLE_NS;
    private static final int PAD = 21;

    // scipy.signal.butter(3, [0.9, 5], fs=25, btype="bandpass", output="sos").
    // Each row contains b0, b1, b2, a1, a2, followed by scipy.signal.sosfilt_zi.
    private static final double[][] SECTIONS = {
            {0.06143164770742527, 0.12286329541485054, 0.06143164770742527,
                    -1.082261520072482, 0.2769486683091103, 1.2007296867995556, -0.28812225307553263},
            {1., 0., -1., -0.519866990693303, 0.4776825013157519, -1.2621613345069818, -1.2621613345069813},
            {1., -2., 1., -1.7855347682225018, 0.8369826456332382, 0., 0.}
    };

    private record Sample(long time, int value) {}
    private final ArrayDeque<Sample> samples = new ArrayDeque<>();
    private long latest;

    boolean add(long time, int value) {
        if (time <= latest) return false;
        if (value == 0 || time - latest > MAX_GAP_NS) samples.clear();
        latest = time;
        if (value != 0) samples.addLast(new Sample(time, value));
        while (!samples.isEmpty() && (samples.size() > 2048
                || samples.getFirst().time < time - WINDOW_NS - SAMPLE_NS)) {
            samples.removeFirst();
        }
        return true;
    }

    long latest() { return latest; }

    int secondsBuffered() {
        if (samples.isEmpty()) return 0;
        return (int) Math.min(30, (latest - samples.getFirst().time + SAMPLE_NS) / SECOND_NS);
    }

    float[] prepare() {
        if (secondsBuffered() < 30) return null;
        long start = latest + SAMPLE_NS - WINDOW_NS;
        Sample[] points = samples.toArray(new Sample[0]);
        int left = 0;
        while (points[left].time < start) left++;
        if (points.length - left < 625 || points[left].time - start > 100_000_000L) return null;
        double[] signal = new double[SIZE];
        for (int i = 0; i < SIZE; i++) {
            long at = start + i * SAMPLE_NS;
            while (left + 1 < points.length && points[left + 1].time <= at) left++;
            Sample a = points[left];
            signal[i] = a.value;
            if (at > a.time && left + 1 < points.length) {
                Sample b = points[left + 1];
                signal[i] += ((double) b.value - a.value) * (at - a.time) / (b.time - a.time);
            }
        }
        return filter(signal);
    }

    private static float[] filter(double[] signal) {
        double[] extended = new double[SIZE + 2 * PAD];
        for (int i = 0; i < PAD; i++) {
            extended[i] = 2 * signal[0] - signal[PAD - i];
            extended[PAD + SIZE + i] = 2 * signal[SIZE - 1] - signal[SIZE - 2 - i];
        }
        double rawMin = Double.POSITIVE_INFINITY;
        double rawMax = Double.NEGATIVE_INFINITY;
        for (double value : signal) {
            rawMin = Math.min(rawMin, value);
            rawMax = Math.max(rawMax, value);
        }
        if (rawMax - rawMin < 1e-8) return null;
        System.arraycopy(signal, 0, extended, PAD, SIZE);
        pass(extended, 0, 1);
        pass(extended, extended.length - 1, -1);
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (int i = PAD; i < PAD + SIZE; i++) {
            min = Math.min(min, extended[i]);
            max = Math.max(max, extended[i]);
        }
        if (max - min < 1e-8) return null;
        float[] result = new float[SIZE];
        for (int i = 0; i < SIZE; i++) result[i] = 1f - (float) ((extended[PAD + i] - min) / (max - min));
        return result;
    }

    private static void pass(double[] values, int start, int direction) {
        double endpoint = values[start];
        for (double[] section : SECTIONS) {
            double z0 = section[5] * endpoint;
            double z1 = section[6] * endpoint;
            for (int i = start; i >= 0 && i < values.length; i += direction) {
                double x = values[i];
                double y = section[0] * x + z0;
                z0 = section[1] * x - section[3] * y + z1;
                z1 = section[2] * x - section[4] * y;
                values[i] = y;
            }
        }
    }
}
