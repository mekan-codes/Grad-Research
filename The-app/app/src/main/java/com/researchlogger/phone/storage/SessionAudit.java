package com.researchlogger.phone.storage;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.util.Locale;

/** Audits the actual exported files before participant recruitment. */
public final class SessionAudit {
    private static final long LARGE_GAP_NS = 1_000_000_000L;

    public static final class Result {
        public final StreamStats ppg;
        public final StreamStats imu;
        public final StreamStats ecg;
        public final int markerCount;
        public final boolean nonzeroStreams;
        public final boolean ppgSignalPresent;
        public final boolean ratesPlausible;
        public final boolean markersPresent;
        public final boolean synchronizationPlausible;
        public final boolean finalTransferComplete;
        public final boolean gapsAcceptable;
        public final boolean passed;

        private Result(StreamStats ppg, StreamStats imu, StreamStats ecg, int markerCount,
                       boolean finalTransferComplete) {
            this.ppg = ppg;
            this.imu = imu;
            this.ecg = ecg;
            this.markerCount = markerCount;
            this.nonzeroStreams = ppg.rows > 0 && imu.rows > 0 && ecg.rows > 0;
            this.ppgSignalPresent = ppg.rows > 0
                    && ppg.nonzeroValueRows * 2L >= ppg.rows
                    && ppg.maxNonzeroValue > ppg.minNonzeroValue;
            this.ratesPlausible = within(ppg.signalHz(), 20.0, 30.0)
                    && within(imu.hz(), 20.0, 30.0)
                    && within(ecg.hz(), 120.0, 140.0);
            this.markersPresent = markerCount > 0;
            long latestStart = Math.max(ppg.firstSignalNs, Math.max(imu.firstNs, ecg.firstNs));
            long earliestEnd = Math.min(ppg.lastSignalNs, Math.min(imu.lastNs, ecg.lastNs));
            long earliestStart = Math.min(ppg.firstSignalNs, Math.min(imu.firstNs, ecg.firstNs));
            this.synchronizationPlausible = nonzeroStreams && ppg.nonzeroValueRows > 0
                    && earliestEnd > latestStart
                    && latestStart - earliestStart <= 30_000_000_000L;
            this.finalTransferComplete = finalTransferComplete;
            this.gapsAcceptable = ppg.monotonic && imu.monotonic && ecg.monotonic
                    && ppg.maxSignalGapNs <= LARGE_GAP_NS
                    && imu.maxGapNs <= LARGE_GAP_NS
                    && ecg.maxGapNs <= LARGE_GAP_NS;
            this.passed = nonzeroStreams && ppgSignalPresent && ratesPlausible && markersPresent
                    && synchronizationPlausible && finalTransferComplete && gapsAcceptable;
        }

        public String summary() {
            return (passed ? "PASS" : "FAIL")
                    + String.format(Locale.US,
                    " | PPG %.2f Hz (%d), IMU %.2f Hz (%d), ECG %.2f Hz (%d), markers %d, transfer %s",
                    ppg.signalHz(), ppg.rows, imu.hz(), imu.rows, ecg.hz(), ecg.rows, markerCount,
                    finalTransferComplete ? "complete" : "incomplete")
                    + (ppgSignalPresent ? "" : " | PPG signal flat or mostly zero");
        }

        public void writeJson(File file) throws IOException {
            try (BufferedWriter writer = new BufferedWriter(new FileWriter(file, false))) {
                writer.write("{\n");
                writer.write("  \"pilot_passed\": " + passed + ",\n");
                writer.write("  \"nonzero_ppg_imu_ecg\": " + nonzeroStreams + ",\n");
                writer.write("  \"ppg_signal_present\": " + ppgSignalPresent + ",\n");
                writer.write("  \"rates_plausible\": " + ratesPlausible + ",\n");
                writer.write("  \"event_markers_present\": " + markersPresent + ",\n");
                writer.write("  \"cross_device_synchronization_plausible\": " + synchronizationPlausible + ",\n");
                writer.write("  \"final_watch_transfer_complete\": " + finalTransferComplete + ",\n");
                writer.write("  \"no_large_or_nonmonotonic_gaps\": " + gapsAcceptable + ",\n");
                writer.write(String.format(Locale.US,
                        "  \"ppg\": {\"rows\": %d, \"nonzero_rows\": %d, \"min\": %d, \"max\": %d, \"effective_hz\": %.6f, \"max_gap_ms\": %.3f},\n",
                        ppg.rows, ppg.nonzeroValueRows, ppg.minValue, ppg.maxValue,
                        ppg.signalHz(), ppg.maxSignalGapNs / 1_000_000.0));
                writer.write(String.format(Locale.US,
                        "  \"imu\": {\"rows\": %d, \"effective_hz\": %.6f, \"max_gap_ms\": %.3f},\n",
                        imu.rows, imu.hz(), imu.maxGapNs / 1_000_000.0));
                writer.write(String.format(Locale.US,
                        "  \"ecg\": {\"rows\": %d, \"effective_hz\": %.6f, \"max_gap_ms\": %.3f},\n",
                        ecg.rows, ecg.hz(), ecg.maxGapNs / 1_000_000.0));
                writer.write("  \"marker_count\": " + markerCount + "\n");
                writer.write("}\n");
            }
        }
    }

    public static final class StreamStats {
        public long rows;
        public long firstNs = Long.MAX_VALUE;
        public long lastNs = Long.MIN_VALUE;
        public long maxGapNs;
        public boolean monotonic = true;
        public long nonzeroValueRows;
        public long minValue = Long.MAX_VALUE;
        public long maxValue = Long.MIN_VALUE;
        public long minNonzeroValue = Long.MAX_VALUE;
        public long maxNonzeroValue = Long.MIN_VALUE;
        public long firstSignalNs = Long.MAX_VALUE;
        public long lastSignalNs = Long.MIN_VALUE;
        public long maxSignalGapNs;

        public double hz() {
            if (rows < 2 || lastNs <= firstNs) return 0.0;
            return (rows - 1L) * 1_000_000_000.0 / (lastNs - firstNs);
        }

        public double signalHz() {
            if (nonzeroValueRows < 2 || lastSignalNs <= firstSignalNs) return 0.0;
            return (nonzeroValueRows - 1L) * 1_000_000_000.0
                    / (lastSignalNs - firstSignalNs);
        }
    }

    public static Result evaluate(File folder) throws IOException {
        StreamStats ppg = scan(new File(folder, "watch_ppg.csv"), true);
        StreamStats imu = scan(new File(folder, "watch_imu.csv"), false);
        StreamStats ecg = scan(new File(folder, "polar_ecg.csv"), false);
        int markerCount = countMarkers(new File(folder, "events.csv"));
        boolean transferred = new File(folder, ".watch_ppg_received").isFile()
                && new File(folder, ".watch_imu_received").isFile();
        return new Result(ppg, imu, ecg, markerCount, transferred);
    }

    private static StreamStats scan(File file, boolean inspectPpgValue) throws IOException {
        StreamStats result = new StreamStats();
        if (!file.isFile()) {
            if (inspectPpgValue) {
                result.minValue = 0L;
                result.maxValue = 0L;
            }
            return result;
        }
        try (BufferedReader reader = new BufferedReader(new FileReader(file))) {
            reader.readLine();
            String line;
            long previous = Long.MIN_VALUE;
            while ((line = reader.readLine()) != null) {
                int comma = line.indexOf(',');
                if (comma <= 0) continue;
                long timestamp;
                try {
                    timestamp = Long.parseLong(line.substring(0, comma).trim());
                } catch (NumberFormatException ignored) {
                    continue;
                }
                if (result.rows == 0) result.firstNs = timestamp;
                if (previous != Long.MIN_VALUE) {
                    long gap = timestamp - previous;
                    if (gap <= 0L) result.monotonic = false;
                    if (gap > result.maxGapNs) result.maxGapNs = gap;
                }
                previous = timestamp;
                result.lastNs = timestamp;
                result.rows++;
                if (inspectPpgValue) {
                    int secondComma = line.indexOf(',', comma + 1);
                    if (secondComma > comma) {
                        int nextComma = line.indexOf(',', secondComma + 1);
                        String valueCell = nextComma < 0
                                ? line.substring(secondComma + 1)
                                : line.substring(secondComma + 1, nextComma);
                        try {
                            long value = Long.parseLong(valueCell.trim());
                            if (value != 0L) {
                                if (result.nonzeroValueRows == 0L) result.firstSignalNs = timestamp;
                                if (result.lastSignalNs != Long.MIN_VALUE) {
                                    result.maxSignalGapNs = Math.max(result.maxSignalGapNs,
                                            timestamp - result.lastSignalNs);
                                }
                                result.lastSignalNs = timestamp;
                                result.nonzeroValueRows++;
                                result.minNonzeroValue = Math.min(result.minNonzeroValue, value);
                                result.maxNonzeroValue = Math.max(result.maxNonzeroValue, value);
                            }
                            if (value < result.minValue) result.minValue = value;
                            if (value > result.maxValue) result.maxValue = value;
                        } catch (NumberFormatException ignored) {
                        }
                    }
                }
            }
        }
        if (inspectPpgValue && result.rows == 0) {
            result.minValue = 0L;
            result.maxValue = 0L;
        }
        return result;
    }

    private static int countMarkers(File file) throws IOException {
        if (!file.isFile()) return 0;
        int count = 0;
        try (BufferedReader reader = new BufferedReader(new FileReader(file))) {
            reader.readLine();
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.contains(",marker,")) count++;
            }
        }
        return count;
    }

    private static boolean within(double value, double minimum, double maximum) {
        return value >= minimum && value <= maximum;
    }

    private SessionAudit() {
    }
}
