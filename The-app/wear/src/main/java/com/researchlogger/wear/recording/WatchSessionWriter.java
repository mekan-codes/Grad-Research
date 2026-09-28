package com.researchlogger.wear.recording;

import android.content.Context;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;

/** Durable on-watch storage used as the authoritative backup for long sessions. */
public final class WatchSessionWriter {
    public static final String PPG_FILE = "watch_ppg.csv";
    public static final String IMU_FILE = "watch_imu.csv";

    private final File directory;
    private final File ppgFile;
    private final File imuFile;
    private final long sessionStartEpochNs;
    private BufferedWriter ppgWriter;
    private BufferedWriter imuWriter;
    private long rowsSinceFlush;
    private long lastPpgNs = Long.MIN_VALUE;
    private long lastImuNs = Long.MIN_VALUE;

    public WatchSessionWriter(Context context, String sessionId, long sessionStartEpochNs) {
        this.directory = new File(context.getFilesDir(), "watch_sessions/" + safe(sessionId));
        this.ppgFile = new File(directory, PPG_FILE);
        this.imuFile = new File(directory, IMU_FILE);
        this.sessionStartEpochNs = sessionStartEpochNs;
    }

    public synchronized void open() throws IOException {
        if (!directory.exists() && !directory.mkdirs()) {
            throw new IOException("Could not create watch session directory");
        }
        ppgWriter = writer(ppgFile, "timestamp_ns,elapsed_ms,ppg_green");
        imuWriter = writer(imuFile, "timestamp_ns,elapsed_ms,accel_x,accel_y,accel_z");
    }

    public synchronized long appendPpg(long timestampNs, int value) throws IOException {
        long safeTimestamp = timestampNs <= lastPpgNs ? lastPpgNs + 1L : timestampNs;
        lastPpgNs = safeTimestamp;
        ppgWriter.write(safeTimestamp + "," + elapsedMs(safeTimestamp) + "," + value);
        ppgWriter.newLine();
        flushPeriodically();
        return safeTimestamp;
    }

    public synchronized long appendImu(long timestampNs, float x, float y, float z) throws IOException {
        long safeTimestamp = timestampNs <= lastImuNs ? lastImuNs + 1L : timestampNs;
        lastImuNs = safeTimestamp;
        imuWriter.write(safeTimestamp + "," + elapsedMs(safeTimestamp) + "," + x + "," + y + "," + z);
        imuWriter.newLine();
        flushPeriodically();
        return safeTimestamp;
    }

    public synchronized void flush() {
        tryFlush(ppgWriter);
        tryFlush(imuWriter);
        rowsSinceFlush = 0L;
    }

    public synchronized void close() {
        closeWriter(ppgWriter);
        closeWriter(imuWriter);
        ppgWriter = null;
        imuWriter = null;
    }

    public File getPpgFile() {
        return ppgFile;
    }

    public File getImuFile() {
        return imuFile;
    }

    public static void deleteAcknowledged(Context context, String sessionId, String fileName) {
        if (!PPG_FILE.equals(fileName) && !IMU_FILE.equals(fileName)) {
            return;
        }
        File directory = new File(context.getFilesDir(), "watch_sessions/" + safe(sessionId));
        File target = new File(directory, fileName);
        if (target.exists()) {
            target.delete();
        }
        File[] remaining = directory.listFiles();
        if (remaining != null && remaining.length == 0) {
            directory.delete();
        }
    }

    private void flushPeriodically() {
        rowsSinceFlush++;
        if (rowsSinceFlush >= 250L) {
            flush();
        }
    }

    private long elapsedMs(long timestampNs) {
        return Math.max(0L, (timestampNs - sessionStartEpochNs) / 1_000_000L);
    }

    private static BufferedWriter writer(File file, String header) throws IOException {
        BufferedWriter result = new BufferedWriter(new OutputStreamWriter(
                new FileOutputStream(file, false), StandardCharsets.UTF_8));
        result.write(header);
        result.newLine();
        result.flush();
        return result;
    }

    private static void tryFlush(BufferedWriter writer) {
        if (writer == null) return;
        try {
            writer.flush();
        } catch (IOException ignored) {
        }
    }

    private static void closeWriter(BufferedWriter writer) {
        if (writer == null) return;
        try {
            writer.flush();
            writer.close();
        } catch (IOException ignored) {
        }
    }

    private static String safe(String value) {
        return value == null ? "unknown" : value.replaceAll("[^A-Za-z0-9_.-]", "_");
    }
}
