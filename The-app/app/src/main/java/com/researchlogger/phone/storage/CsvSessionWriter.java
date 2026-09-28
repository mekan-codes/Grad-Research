package com.researchlogger.phone.storage;

import android.content.Context;
import android.os.Build;
import android.os.Environment;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.time.Instant;
import java.util.Date;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.TimeZone;

public final class CsvSessionWriter {
    public static final String PPG_HEADER = "timestamp_ns,elapsed_ms,ppg_green";
    public static final String IMU_HEADER = "timestamp_ns,elapsed_ms,accel_x,accel_y,accel_z";
    public static final String ECG_HEADER = "timestamp_ns,elapsed_ms,ecg_uv";
    public static final String EVENTS_HEADER = "timestamp_ns,elapsed_ms,event_type,event_value";

    private static final long NS_PER_MS = 1_000_000L;

    private final Object lock = new Object();
    private final String sessionId;
    private final File folder;
    private BufferedWriter ppgWriter;
    private BufferedWriter imuWriter;
    private BufferedWriter ecgWriter;
    private BufferedWriter eventsWriter;
    private long linesSinceFlush;

    public CsvSessionWriter(Context context, String sessionId) {
        this.sessionId = sessionId;
        File base = new File(context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS), "sessions");
        this.folder = new File(base, sessionId);
    }

    public static String newSessionId() {
        SimpleDateFormat format = new SimpleDateFormat("'session_'yyyyMMdd_HHmmss", Locale.US);
        format.setTimeZone(TimeZone.getDefault());
        return format.format(new Date());
    }

    public void open() throws IOException {
        synchronized (lock) {
            if (!folder.exists() && !folder.mkdirs()) {
                throw new IOException("Could not create " + folder.getAbsolutePath());
            }
            ppgWriter = openCsv("watch_ppg.csv", PPG_HEADER);
            imuWriter = openCsv("watch_imu.csv", IMU_HEADER);
            ecgWriter = openCsv("polar_ecg.csv", ECG_HEADER);
            eventsWriter = openCsv("events.csv", EVENTS_HEADER);
        }
    }

    public File getFolder() {
        return folder;
    }

    public String getSessionId() {
        return sessionId;
    }

    public void appendPpg(long timestampNs, int ppgGreen) {
        append(ppgWriter, timestampNs + "," + elapsedMs(timestampNs) + "," + ppgGreen);
    }

    public void appendImu(long timestampNs, float x, float y, float z) {
        append(imuWriter, timestampNs + "," + elapsedMs(timestampNs) + "," + x + "," + y + "," + z);
    }

    public void appendEcg(long timestampNs, int ecgUv) {
        append(ecgWriter, timestampNs + "," + elapsedMs(timestampNs) + "," + ecgUv);
    }

    public void appendEvent(long timestampNs, String event, String label) {
        append(eventsWriter, timestampNs + "," + elapsedMs(timestampNs) + "," + csv(event) + "," + csv(label));
        flush();
    }

    public void writeMetadata(SessionMetadata metadata) throws Exception {
        synchronized (lock) {
            File target = new File(folder, "metadata.json");
            try (BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(
                    new FileOutputStream(target, false), StandardCharsets.UTF_8))) {
                writer.write(metadata.toJson().toString(2));
                writer.newLine();
            }
        }
    }

    public void flush() {
        synchronized (lock) {
            tryFlush(ppgWriter);
            tryFlush(imuWriter);
            tryFlush(ecgWriter);
            tryFlush(eventsWriter);
            linesSinceFlush = 0;
        }
    }

    public void close() {
        synchronized (lock) {
            closeWriter(ppgWriter);
            closeWriter(imuWriter);
            closeWriter(ecgWriter);
            closeWriter(eventsWriter);
            ppgWriter = null;
            imuWriter = null;
            ecgWriter = null;
            eventsWriter = null;
        }
    }

    private BufferedWriter openCsv(String name, String header) throws IOException {
        BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(
                new FileOutputStream(new File(folder, name), false), StandardCharsets.UTF_8));
        writer.write(header);
        writer.newLine();
        writer.flush();
        return writer;
    }

    private void append(BufferedWriter writer, String line) {
        synchronized (lock) {
            if (writer == null) {
                return;
            }
            try {
                writer.write(line);
                writer.newLine();
                linesSinceFlush++;
                if (linesSinceFlush >= 250) {
                    flush();
                }
            } catch (IOException e) {
                throw new IllegalStateException(e);
            }
        }
    }

    private long elapsedMs(long timestampNs) {
        return Math.max(0L, (timestampNs - SessionMetadata.sessionStartNs) / NS_PER_MS);
    }

    private static String csv(String value) {
        String text = value == null ? "" : value;
        if (!text.contains(",") && !text.contains("\"") && !text.contains("\n") && !text.contains("\r")) {
            return text;
        }
        return "\"" + text.replace("\"", "\"\"") + "\"";
    }

    private static void tryFlush(BufferedWriter writer) {
        if (writer != null) {
            try {
                writer.flush();
            } catch (IOException ignored) {
            }
        }
    }

    private static void closeWriter(BufferedWriter writer) {
        if (writer != null) {
            try {
                writer.flush();
                writer.close();
            } catch (IOException ignored) {
            }
        }
    }

    public static final class SessionMetadata {
        public static volatile long sessionStartNs;

        public String sessionId;
        public String startTimeUtc;
        public String stopTimeUtc;
        public String watchModel;
        public String phoneModel = Build.MANUFACTURER + " " + Build.MODEL;
        public String polarDeviceId;
        public long ppgCount;
        public long imuCount;
        public long ecgCount;
        public double ppgHz;
        public double imuHz;
        public double ecgHz;
        public boolean ppgMonotonic = true;
        public boolean imuMonotonic = true;
        public boolean ecgMonotonic = true;
        public final LinkedHashSet<String> warnings = new LinkedHashSet<>();

        public JSONObject toJson() throws Exception {
            JSONObject json = new JSONObject();
            json.put("session_id", sessionId);
            json.put("start_time_utc", startTimeUtc);
            json.put("stop_time_utc", stopTimeUtc == null ? JSONObject.NULL : stopTimeUtc);
            json.put("watch_model", watchModel == null ? JSONObject.NULL : watchModel);
            json.put("phone_model", phoneModel);
            json.put("polar_device_id", polarDeviceId == null ? JSONObject.NULL : polarDeviceId);
            json.put("ppg_channel", "green");
            json.put("ppg_sampling_rate_hz", 25);
            json.put("imu_sampling_rate_hz", 25);
            json.put("ecg_source", "Polar H10");
            json.put("ecg_sampling_rate_hz", 130);
            json.put("ecg_unit", "microvolts");
            json.put("timestamp_unit", "nanoseconds");
            json.put("sample_counts", new JSONObject()
                    .put("watch_ppg", ppgCount)
                    .put("watch_imu", imuCount)
                    .put("polar_ecg", ecgCount));
            json.put("effective_hz", new JSONObject()
                    .put("watch_ppg", ppgHz)
                    .put("watch_imu", imuHz)
                    .put("polar_ecg", ecgHz));
            json.put("monotonic", new JSONObject()
                    .put("watch_ppg", ppgMonotonic)
                    .put("watch_imu", imuMonotonic)
                    .put("polar_ecg", ecgMonotonic));
            json.put("warnings", new JSONArray(warnings));
            return json;
        }

        public static String utcNow() {
            return Instant.now().toString();
        }

        public void warn(String warning) {
            warnings.add(warning);
        }

        public void warnAll(List<String> values) {
            for (String value : values) {
                warn(value);
            }
        }
    }
}
