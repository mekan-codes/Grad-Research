package com.researchlogger.phone;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import com.researchlogger.phone.storage.CsvSessionWriter;

import org.junit.Test;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

public final class LongRecordingSimulationTest {
    private static final int PPG_COUNT = 90_000;
    private static final int IMU_COUNT = 90_000;
    private static final int ECG_COUNT = 468_000;
    private static final long START_NS = 5_000_000_000L;
    private static final long PPG_INTERVAL_NS = 1_000_000_000L / 25L;
    private static final long ECG_INTERVAL_NS = 1_000_000_000L / 130L;

    @Test
    public void simulatedOneHourRecordingStreamsRequiredFiles() throws Exception {
        File folder = Files.createTempDirectory("session_20260101_000000").toFile();
        long before = usedMemory();

        writePpg(new File(folder, "watch_ppg.csv"));
        writeImu(new File(folder, "watch_imu.csv"));
        writeEcg(new File(folder, "polar_ecg.csv"));
        writeEvents(new File(folder, "events.csv"));

        System.gc();
        long after = usedMemory();
        assertTrue("simulation should not retain full sample arrays", after - before < 64L * 1024L * 1024L);

        assertFile(new File(folder, "watch_ppg.csv"), CsvSessionWriter.PPG_HEADER, PPG_COUNT, 1);
        assertFile(new File(folder, "watch_imu.csv"), CsvSessionWriter.IMU_HEADER, IMU_COUNT, 1);
        assertFile(new File(folder, "polar_ecg.csv"), CsvSessionWriter.ECG_HEADER, ECG_COUNT, 1);
        assertFile(new File(folder, "events.csv"), CsvSessionWriter.EVENTS_HEADER, 2, 1);
    }

    private void writePpg(File file) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(file.toPath(), StandardCharsets.UTF_8)) {
            writer.write(CsvSessionWriter.PPG_HEADER);
            writer.newLine();
            for (int i = 0; i < PPG_COUNT; i++) {
                long ts = START_NS + (i * PPG_INTERVAL_NS);
                writer.write(ts + "," + ((ts - START_NS) / 1_000_000L) + "," + (2000 + (i % 100)));
                writer.newLine();
            }
        }
    }

    private void writeImu(File file) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(file.toPath(), StandardCharsets.UTF_8)) {
            writer.write(CsvSessionWriter.IMU_HEADER);
            writer.newLine();
            for (int i = 0; i < IMU_COUNT; i++) {
                long ts = START_NS + (i * PPG_INTERVAL_NS);
                writer.write(ts + "," + ((ts - START_NS) / 1_000_000L) + ",0.1,0.2,0.3");
                writer.newLine();
            }
        }
    }

    private void writeEcg(File file) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(file.toPath(), StandardCharsets.UTF_8)) {
            writer.write(CsvSessionWriter.ECG_HEADER);
            writer.newLine();
            for (int i = 0; i < ECG_COUNT; i++) {
                long ts = START_NS + (i * ECG_INTERVAL_NS);
                writer.write(ts + "," + ((ts - START_NS) / 1_000_000L) + "," + (i % 400));
                writer.newLine();
            }
        }
    }

    private void writeEvents(File file) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(file.toPath(), StandardCharsets.UTF_8)) {
            writer.write(CsvSessionWriter.EVENTS_HEADER);
            writer.newLine();
            writer.write(START_NS + ",0,start_recording,start_recording");
            writer.newLine();
            writer.write((START_NS + 3_600_000_000_000L) + ",3600000,stop_recording,stop_recording");
            writer.newLine();
        }
    }

    private void assertFile(File file, String header, int expectedRows, int timestampColumn) throws IOException {
        int rows = 0;
        long previousTimestamp = Long.MIN_VALUE;
        try (BufferedReader reader = Files.newBufferedReader(file.toPath(), StandardCharsets.UTF_8)) {
            assertEquals(header, reader.readLine());
            String line;
            while ((line = reader.readLine()) != null) {
                String[] cells = line.split(",");
                long timestamp = Long.parseLong(cells[timestampColumn - 1]);
                assertTrue("timestamps must be monotonic in " + file.getName(), timestamp > previousTimestamp);
                previousTimestamp = timestamp;
                rows++;
            }
        }
        assertEquals(expectedRows, rows);
    }

    private long usedMemory() {
        Runtime runtime = Runtime.getRuntime();
        return runtime.totalMemory() - runtime.freeMemory();
    }
}
