package com.researchlogger.phone;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.researchlogger.phone.storage.SessionAudit;

import org.junit.Test;

import java.io.BufferedWriter;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

public final class SessionAuditTest {
    @Test
    public void completeSynchronizedPilotPasses() throws Exception {
        File folder = Files.createTempDirectory("pilot_pass").toFile();
        writeStream(new File(folder, "watch_ppg.csv"), "timestamp_ns,elapsed_ms,ppg_green", 25, 60, 1);
        writeStream(new File(folder, "watch_imu.csv"), "timestamp_ns,elapsed_ms,acc_x,acc_y,acc_z", 25, 60, 3);
        writeStream(new File(folder, "polar_ecg.csv"), "timestamp_ns,elapsed_ms,ecg_uv", 130, 60, 1);
        Files.write(new File(folder, "events.csv").toPath(),
                "timestamp_ns,elapsed_ms,event,label\n1000000000,0,marker,REST\n"
                        .getBytes(StandardCharsets.UTF_8));
        assertTrue(new File(folder, ".watch_ppg_received").createNewFile());
        assertTrue(new File(folder, ".watch_imu_received").createNewFile());

        SessionAudit.Result result = SessionAudit.evaluate(folder);

        assertTrue(result.summary(), result.passed);
        assertTrue(result.ppgSignalPresent);
    }

    @Test
    public void flatZeroPpgFailsEvenWithPlausibleRateAndAllFiles() throws Exception {
        File folder = Files.createTempDirectory("pilot_flat_ppg").toFile();
        writeStream(new File(folder, "watch_ppg.csv"), "timestamp_ns,elapsed_ms,ppg_green",
                25, 60, 1, true);
        writeStream(new File(folder, "watch_imu.csv"), "timestamp_ns,elapsed_ms,acc_x,acc_y,acc_z",
                25, 60, 3);
        writeStream(new File(folder, "polar_ecg.csv"), "timestamp_ns,elapsed_ms,ecg_uv",
                130, 60, 1);
        Files.write(new File(folder, "events.csv").toPath(),
                "timestamp_ns,elapsed_ms,event,label\n1000000000,0,marker,REST\n"
                        .getBytes(StandardCharsets.UTF_8));
        assertTrue(new File(folder, ".watch_ppg_received").createNewFile());
        assertTrue(new File(folder, ".watch_imu_received").createNewFile());

        SessionAudit.Result result = SessionAudit.evaluate(folder);

        assertTrue(result.nonzeroStreams);
        assertFalse(result.ratesPlausible);
        assertFalse(result.ppgSignalPresent);
        assertFalse(result.summary(), result.passed);
    }

    @Test
    public void initialZeroWarmupIsIgnoredButLaterDropoutFails() throws Exception {
        File folder = Files.createTempDirectory("pilot_warmup").toFile();
        File ppg = new File(folder, "watch_ppg.csv");
        writePpgWithWarmup(ppg, false);
        writeStream(new File(folder, "watch_imu.csv"),
                "timestamp_ns,elapsed_ms,accel_x,accel_y,accel_z", 25, 60, 3);
        writeStream(new File(folder, "polar_ecg.csv"),
                "timestamp_ns,elapsed_ms,ecg_uv", 130, 60, 1);
        Files.write(new File(folder, "events.csv").toPath(),
                "timestamp_ns,elapsed_ms,event,label\n1000000000,0,marker,REST\n"
                        .getBytes(StandardCharsets.UTF_8));
        assertTrue(new File(folder, ".watch_ppg_received").createNewFile());
        assertTrue(new File(folder, ".watch_imu_received").createNewFile());

        SessionAudit.Result recovered = SessionAudit.evaluate(folder);
        assertTrue(recovered.summary(), recovered.passed);
        assertTrue(recovered.ppg.maxGapNs > 1_000_000_000L);
        assertTrue(recovered.ppg.maxSignalGapNs < 1_000_000_000L);

        writePpgWithWarmup(ppg, true);
        SessionAudit.Result dropout = SessionAudit.evaluate(folder);
        assertFalse(dropout.summary(), dropout.passed);
        assertFalse(dropout.gapsAcceptable);
    }

    @Test
    public void missingWatchStreamsFails() throws Exception {
        File folder = Files.createTempDirectory("pilot_fail").toFile();
        writeStream(new File(folder, "polar_ecg.csv"), "timestamp_ns,elapsed_ms,ecg_uv", 130, 10, 1);
        Files.write(new File(folder, "watch_ppg.csv").toPath(),
                "timestamp_ns,elapsed_ms,ppg_green\n".getBytes(StandardCharsets.UTF_8));
        Files.write(new File(folder, "watch_imu.csv").toPath(),
                "timestamp_ns,elapsed_ms,acc_x,acc_y,acc_z\n".getBytes(StandardCharsets.UTF_8));
        Files.write(new File(folder, "events.csv").toPath(),
                "timestamp_ns,elapsed_ms,event,label\n".getBytes(StandardCharsets.UTF_8));

        SessionAudit.Result result = SessionAudit.evaluate(folder);

        assertFalse(result.passed);
        assertFalse(result.nonzeroStreams);
        assertFalse(result.finalTransferComplete);
    }

    private void writeStream(File file, String header, int hz, int seconds, int valueColumns) throws Exception {
        writeStream(file, header, hz, seconds, valueColumns, false);
    }

    private void writeStream(File file, String header, int hz, int seconds, int valueColumns,
                             boolean flatZero) throws Exception {
        long start = 1_800_000_000_000_000_000L;
        long interval = 1_000_000_000L / hz;
        int rows = hz * seconds;
        try (BufferedWriter writer = Files.newBufferedWriter(file.toPath(), StandardCharsets.UTF_8)) {
            writer.write(header);
            writer.newLine();
            for (int i = 0; i < rows; i++) {
                long timestamp = start + i * interval;
                writer.write(timestamp + "," + (i * 1000L / hz));
                for (int column = 0; column < valueColumns; column++) {
                    int value = flatZero ? 0
                            : file.getName().equals("watch_ppg.csv") && column == 0
                            ? 100 + i % 40 : 1;
                    writer.write("," + value);
                }
                writer.newLine();
            }
        }
    }

    private void writePpgWithWarmup(File file, boolean laterDropout) throws Exception {
        long start = 1_800_000_000_000_000_000L;
        try (BufferedWriter writer = Files.newBufferedWriter(file.toPath(), StandardCharsets.UTF_8)) {
            writer.write("timestamp_ns,elapsed_ms,ppg_green\n");
            for (int i = 0; i < 25 * 60; i++) {
                long timestamp = start + i * 40_000_000L
                        + (i >= 200 ? 2_500_000_000L : 0L);
                int value = i < 200 || laterDropout && i >= 400 && i < 450
                        ? 0 : 100 + i % 40;
                writer.write(timestamp + "," + (i * 40L) + "," + value + "\n");
            }
        }
    }
}
