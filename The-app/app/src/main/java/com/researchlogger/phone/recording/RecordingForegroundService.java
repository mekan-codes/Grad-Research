package com.researchlogger.phone.recording;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.SystemClock;

import com.researchlogger.phone.polar.PolarH10Recorder;
import com.researchlogger.phone.storage.CsvSessionWriter;
import com.researchlogger.phone.storage.CsvSessionWriter.SessionMetadata;
import com.researchlogger.phone.wear.WearCommandClient;
import com.researchlogger.phone.wear.WearProtocol;

import org.json.JSONObject;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.PriorityQueue;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class RecordingForegroundService extends Service implements PolarH10Recorder.Sink {
    public static final String ACTION_START = "com.researchlogger.START";
    public static final String ACTION_STOP = "com.researchlogger.STOP";
    public static final String ACTION_EVENT = "com.researchlogger.EVENT";
    public static final String ACTION_EXPORT = "com.researchlogger.EXPORT";
    public static final String ACTION_STATE = "com.researchlogger.STATE";
    public static final String EXTRA_LABEL = "label";

    private static final int NOTIFICATION_ID = 42;
    private static final String CHANNEL_ID = "recording";
    private static volatile RecordingForegroundService liveService;

    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final PriorityQueue<ImuRow> imuBuffer = new PriorityQueue<>(Comparator.comparingLong(row -> row.timestampNs));
    private final Set<String> warnings = new HashSet<>();

    private WearCommandClient wearCommandClient;
    private PolarH10Recorder polarRecorder;
    private CsvSessionWriter writer;
    private SessionMetadata metadata;
    private boolean recording;
    private long sessionStartNs;
    private long firstPpgNs;
    private long firstImuNs;
    private long firstEcgNs;
    private long lastPpgNs;
    private long lastImuNs;
    private long lastEcgNs;
    private long polarAnchorNs;
    private String statusText = "Idle";
    private String watchStatus = "Watch not connected";
    private String polarStatus = "Polar H10 not connected";

    private final Runnable stateTicker = new Runnable() {
        @Override
        public void run() {
            broadcastState();
            if (recording) {
                handler.postDelayed(this, 1000L);
            }
        }
    };

    public static void receiveWearMessage(Context context, String path, byte[] data) {
        RecordingForegroundService service = liveService;
        if (service != null) {
            service.io.execute(() -> service.handleWearMessage(path, data));
        }
    }

    public static Intent command(Context context, String action) {
        return new Intent(context, RecordingForegroundService.class).setAction(action);
    }

    @Override
    public void onCreate() {
        super.onCreate();
        liveService = this;
        createNotificationChannel();
        wearCommandClient = new WearCommandClient(this);
        polarRecorder = new PolarH10Recorder(this);
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? null : intent.getAction();
        if (ACTION_START.equals(action)) {
            io.execute(this::startRecording);
        } else if (ACTION_STOP.equals(action)) {
            io.execute(this::stopRecording);
        } else if (ACTION_EVENT.equals(action)) {
            String label = intent.getStringExtra(EXTRA_LABEL);
            io.execute(() -> writeEvent(label == null ? "Custom" : label));
        } else if (ACTION_EXPORT.equals(action)) {
            io.execute(this::exportNow);
        }
        return START_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onDestroy() {
        liveService = null;
        io.execute(this::closeActiveObjects);
        io.shutdownNow();
        wearCommandClient.shutdown();
        super.onDestroy();
    }

    private void startRecording() {
        if (recording) {
            return;
        }
        try {
            sessionStartNs = SystemClock.elapsedRealtimeNanos();
            SessionMetadata.sessionStartNs = sessionStartNs;
            String sessionId = CsvSessionWriter.newSessionId();
            writer = new CsvSessionWriter(this, sessionId);
            writer.open();

            metadata = new SessionMetadata();
            metadata.sessionId = sessionId;
            metadata.startTimeUtc = SessionMetadata.utcNow();
            writer.writeMetadata(metadata);

            clearCounters();
            recording = true;
            statusText = "Recording " + sessionId;
            startForeground(NOTIFICATION_ID, notification(statusText));
            writer.appendEvent(sessionStartNs, "start_recording", "start_recording");

            JSONObject payload = new JSONObject()
                    .put("session_id", sessionId)
                    .put("phone_start_elapsed_ns", sessionStartNs);
            wearCommandClient.send(WearProtocol.START_SESSION, payload.toString());
            boolean polarStarted = polarRecorder.start(this);
            if (!polarStarted) {
                warn("Polar ECG did not start");
            }
            handler.post(stateTicker);
            broadcastState();
        } catch (Exception e) {
            warn("Fatal start error: " + clean(e));
            statusText = "Start failed: " + clean(e);
            recording = false;
            broadcastState();
        }
    }

    private void stopRecording() {
        if (!recording) {
            return;
        }
        long stopNs = SystemClock.elapsedRealtimeNanos();
        recording = false;
        wearCommandClient.send(WearProtocol.STOP_SESSION, "");
        polarRecorder.stop();
        flushImuBuffer(Integer.MAX_VALUE);
        writer.appendEvent(stopNs, "stop_recording", "stop_recording");
        validateAndWriteMetadata(stopNs);
        writer.flush();
        writer.close();
        statusText = "Stopped: " + writer.getFolder().getAbsolutePath();
        stopForeground(STOP_FOREGROUND_REMOVE);
        broadcastState();
    }

    private void exportNow() {
        if (writer == null || metadata == null) {
            statusText = "Nothing to export";
            broadcastState();
            return;
        }
        if (recording) {
            flushImuBuffer(64);
            validateAndWriteMetadata(SystemClock.elapsedRealtimeNanos());
            writer.flush();
        }
        statusText = "Export folder: " + writer.getFolder().getAbsolutePath();
        broadcastState();
    }

    private void writeEvent(String label) {
        if (!recording || writer == null) {
            statusText = "Start recording before writing events";
            broadcastState();
            return;
        }
        long timestampNs = SystemClock.elapsedRealtimeNanos();
        writer.appendEvent(timestampNs, "marker", label);
        statusText = "Event: " + label;
        broadcastState();
    }

    private void handleWearMessage(String path, byte[] data) {
        String payload = new String(data, StandardCharsets.UTF_8);
        if (WearProtocol.WATCH_STATUS.equals(path) || WearProtocol.WATCH_STARTED.equals(path)) {
            readWatchStatus(payload);
        } else if (WearProtocol.WATCH_ERROR.equals(path)) {
            warn("Watch error: " + payload);
            watchStatus = "Watch error: " + payload;
        } else if (recording && WearProtocol.WATCH_PPG_BATCH.equals(path)) {
            appendPpgBatch(payload);
        } else if (recording && WearProtocol.WATCH_IMU_BATCH.equals(path)) {
            appendImuBatch(payload);
        } else if (WearProtocol.WATCH_DONE.equals(path)) {
            watchStatus = "Watch stopped";
        }
        broadcastState();
    }

    private void readWatchStatus(String payload) {
        try {
            JSONObject json = new JSONObject(payload);
            watchStatus = json.optString("message", "Watch connected");
            metadata.watchModel = json.optString("watch_model", metadata.watchModel);
        } catch (Exception e) {
            watchStatus = payload.isEmpty() ? "Watch connected" : payload;
        }
    }

    private void appendPpgBatch(String payload) {
        for (String line : payload.split("\\r?\\n")) {
            if (line.trim().isEmpty()) {
                continue;
            }
            String[] cells = line.split(",");
            if (cells.length != 2) {
                warn("Dropped corrupt PPG row from watch");
                continue;
            }
            long timestampNs = sessionStartNs + parseLong(cells[0]);
            int ppg = (int) parseLong(cells[1]);
            if (timestampNs <= lastPpgNs) {
                metadata.ppgMonotonic = false;
                warn("Dropped non-monotonic or duplicate PPG sample");
                continue;
            }
            if (firstPpgNs == 0L) {
                firstPpgNs = timestampNs;
            }
            lastPpgNs = timestampNs;
            metadata.ppgCount++;
            writer.appendPpg(timestampNs, ppg);
        }
    }

    private void appendImuBatch(String payload) {
        for (String line : payload.split("\\r?\\n")) {
            if (line.trim().isEmpty()) {
                continue;
            }
            String[] cells = line.split(",");
            if (cells.length != 4) {
                warn("Dropped corrupt IMU row from watch");
                continue;
            }
            imuBuffer.add(new ImuRow(
                    sessionStartNs + parseLong(cells[0]),
                    parseFloat(cells[1]),
                    parseFloat(cells[2]),
                    parseFloat(cells[3])));
        }
        flushImuBuffer(128);
    }

    private void flushImuBuffer(int keepSize) {
        while (imuBuffer.size() > keepSize) {
            ImuRow row = imuBuffer.poll();
            if (row == null) {
                return;
            }
            if (row.timestampNs <= lastImuNs) {
                metadata.imuMonotonic = false;
                warn("Dropped duplicate or stale IMU sample during reorder");
                continue;
            }
            if (firstImuNs == 0L) {
                firstImuNs = row.timestampNs;
            }
            lastImuNs = row.timestampNs;
            metadata.imuCount++;
            writer.appendImu(row.timestampNs, row.x, row.y, row.z);
        }
    }

    @Override
    public void onEcg(long rawTimestampNs, int ecgUv) {
        if (!recording || writer == null) {
            return;
        }
        if (polarAnchorNs == 0L) {
            polarAnchorNs = rawTimestampNs;
        }
        long timestampNs = sessionStartNs + Math.max(0L, rawTimestampNs - polarAnchorNs);
        if (timestampNs <= lastEcgNs) {
            metadata.ecgMonotonic = false;
            warn("Dropped non-monotonic or duplicate ECG sample");
            return;
        }
        if (firstEcgNs == 0L) {
            firstEcgNs = timestampNs;
        }
        lastEcgNs = timestampNs;
        metadata.ecgCount++;
        writer.appendEcg(timestampNs, ecgUv);
    }

    @Override
    public void onStatus(String status) {
        polarStatus = status;
        broadcastState();
    }

    @Override
    public void onWarning(String warning) {
        warn(warning);
        polarStatus = warning;
        broadcastState();
    }

    @Override
    public long sessionStartNs() {
        return sessionStartNs;
    }

    private void validateAndWriteMetadata(long stopNs) {
        try {
            metadata.stopTimeUtc = recording ? null : SessionMetadata.utcNow();
            long elapsedNs = Math.max(1L, stopNs - sessionStartNs);
            metadata.ppgHz = hz(metadata.ppgCount, firstPpgNs, lastPpgNs, elapsedNs);
            metadata.imuHz = hz(metadata.imuCount, firstImuNs, lastImuNs, elapsedNs);
            metadata.ecgHz = hz(metadata.ecgCount, firstEcgNs, lastEcgNs, elapsedNs);
            if (metadata.ppgCount == 0L) warn("PPG sample count is zero");
            if (metadata.imuCount == 0L) warn("IMU sample count is zero");
            if (metadata.ecgCount == 0L) warn("ECG sample count is zero");
            if (metadata.ppgCount > 0L && Math.abs(metadata.ppgHz - 25.0) > 5.0) warn("PPG effective rate outside 25 Hz tolerance: " + metadata.ppgHz);
            if (metadata.imuCount > 0L && Math.abs(metadata.imuHz - 25.0) > 5.0) warn("IMU effective rate outside 25 Hz tolerance: " + metadata.imuHz);
            if (metadata.ecgCount > 0L && Math.abs(metadata.ecgHz - 130.0) > 10.0) warn("ECG effective rate outside 130 Hz tolerance: " + metadata.ecgHz);
        } catch (Exception ignored) {
        }
        try {
            ArrayList<String> values = new ArrayList<>(warnings);
            metadata.warnAll(values);
            writer.writeMetadata(metadata);
        } catch (Exception e) {
            statusText = "Metadata write failed: " + clean(e);
        }
    }

    private double hz(long count, long firstNs, long lastNs, long fallbackElapsedNs) {
        if (count < 2L) {
            return 0.0;
        }
        long span = lastNs > firstNs ? lastNs - firstNs : fallbackElapsedNs;
        return (count - 1) * 1_000_000_000.0 / span;
    }

    private void warn(String warning) {
        warnings.add(warning);
    }

    private void clearCounters() {
        warnings.clear();
        imuBuffer.clear();
        firstPpgNs = firstImuNs = firstEcgNs = 0L;
        lastPpgNs = lastImuNs = lastEcgNs = 0L;
        polarAnchorNs = 0L;
        watchStatus = "Starting watch";
        polarStatus = "Starting Polar H10";
    }

    private void closeActiveObjects() {
        if (polarRecorder != null) {
            polarRecorder.shutdown();
        }
        if (writer != null) {
            writer.close();
        }
    }

    private void broadcastState() {
        if (metadata != null && recording) {
            long nowNs = SystemClock.elapsedRealtimeNanos();
            long elapsedNs = Math.max(1L, nowNs - sessionStartNs);
            metadata.ppgHz = hz(metadata.ppgCount, firstPpgNs, lastPpgNs, elapsedNs);
            metadata.imuHz = hz(metadata.imuCount, firstImuNs, lastImuNs, elapsedNs);
            metadata.ecgHz = hz(metadata.ecgCount, firstEcgNs, lastEcgNs, elapsedNs);
        }
        Intent intent = new Intent(ACTION_STATE);
        intent.setPackage(getPackageName());
        intent.putExtra("recording", recording);
        intent.putExtra("status", statusText);
        intent.putExtra("watch", watchStatus);
        intent.putExtra("polar", polarStatus);
        intent.putExtra("elapsed_ms", recording ? (SystemClock.elapsedRealtimeNanos() - sessionStartNs) / 1_000_000L : 0L);
        intent.putExtra("ppg_count", metadata == null ? 0L : metadata.ppgCount);
        intent.putExtra("imu_count", metadata == null ? 0L : metadata.imuCount);
        intent.putExtra("ecg_count", metadata == null ? 0L : metadata.ecgCount);
        intent.putExtra("ppg_hz", metadata == null ? 0.0 : metadata.ppgHz);
        intent.putExtra("imu_hz", metadata == null ? 0.0 : metadata.imuHz);
        intent.putExtra("ecg_hz", metadata == null ? 0.0 : metadata.ecgHz);
        intent.putExtra("folder", writer == null ? "" : writer.getFolder().getAbsolutePath());
        sendBroadcast(intent);
    }

    private void createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationChannel channel = new NotificationChannel(
                    CHANNEL_ID,
                    "Research recording",
                    NotificationManager.IMPORTANCE_LOW);
            getSystemService(NotificationManager.class).createNotificationChannel(channel);
        }
    }

    private Notification notification(String text) {
        Notification.Builder builder = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
                ? new Notification.Builder(this, CHANNEL_ID)
                : new Notification.Builder(this);
        return builder
                .setContentTitle("Research Logger")
                .setContentText(text)
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setOngoing(recording)
                .build();
    }

    private static long parseLong(String value) {
        try {
            return Long.parseLong(value.trim());
        } catch (Exception e) {
            return 0L;
        }
    }

    private static float parseFloat(String value) {
        try {
            return Float.parseFloat(value.trim());
        } catch (Exception e) {
            return 0f;
        }
    }

    private static String clean(Throwable throwable) {
        String message = throwable.getMessage();
        return message == null ? throwable.getClass().getSimpleName() : message;
    }

    private static final class ImuRow {
        final long timestampNs;
        final float x;
        final float y;
        final float z;

        ImuRow(long timestampNs, float x, float y, float z) {
            this.timestampNs = timestampNs;
            this.x = x;
            this.y = y;
            this.z = z;
        }
    }
}
