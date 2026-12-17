package com.researchlogger.phone.recording;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.SystemClock;
import android.os.Environment;
import android.os.PowerManager;
import android.util.Log;

import com.google.android.gms.tasks.Tasks;
import com.google.android.gms.wearable.Node;
import com.google.android.gms.wearable.Wearable;
import com.researchlogger.phone.live.LiveHeartRateActivity;
import com.researchlogger.phone.live.LiveMonitor;
import com.researchlogger.phone.polar.PolarH10Recorder;
import com.researchlogger.phone.storage.CsvSessionWriter;
import com.researchlogger.phone.storage.CsvSessionWriter.SessionMetadata;
import com.researchlogger.phone.storage.PublicSessionExporter;
import com.researchlogger.phone.storage.SessionAudit;
import com.researchlogger.phone.wear.WearCommandClient;
import com.researchlogger.phone.wear.WearProtocol;
import com.researchlogger.protocol.ProtocolPlan;
import com.researchlogger.protocol.ProtocolCue;

import org.json.JSONObject;

import java.io.File;
import java.io.FileWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.PriorityQueue;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;

public final class RecordingForegroundService extends Service implements PolarH10Recorder.Sink {
    public static final String ACTION_START = "com.researchlogger.START";
    public static final String ACTION_STOP = "com.researchlogger.STOP";
    public static final String ACTION_EVENT = "com.researchlogger.EVENT";
    public static final String ACTION_EXPORT = "com.researchlogger.EXPORT";
    public static final String ACTION_VALIDATE = "com.researchlogger.VALIDATE";
    public static final String ACTION_REFRESH = "com.researchlogger.REFRESH";
    public static final String ACTION_CONNECT_POLAR = "com.researchlogger.CONNECT_POLAR";
    public static final String ACTION_STATE = "com.researchlogger.STATE";
    public static final String EXTRA_LABEL = "label";
    public static final String ACTION_LIVE_START = "com.researchlogger.LIVE_START";
    public static final String ACTION_LIVE_STOP = "com.researchlogger.LIVE_STOP";
    public static final String ACTION_LIVE_MODE = "com.researchlogger.LIVE_MODE";
    public static final String ACTION_LIVE_STATE = "com.researchlogger.LIVE_STATE";
    public static final String EXTRA_TINY = "tiny";

    private static final int NOTIFICATION_ID = 42;
    private static final String CHANNEL_ID = "recording";
    private static final String LIVE_CHANNEL = "live_heart_rate";
    private static final String TAG = "ResearchLoggerSession";
    private static volatile RecordingForegroundService liveService;

    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final PriorityQueue<ImuRow> imuBuffer = new PriorityQueue<>(Comparator.comparingLong(row -> row.timestampNs));
    private final Set<String> warnings = new HashSet<>();

    private WearCommandClient wearCommandClient;
    private PolarH10Recorder polarRecorder;
    private LiveMonitor monitor;
    private volatile LiveMonitor.State liveState;
    private volatile boolean destroyed;
    private CsvSessionWriter writer;
    private SessionMetadata metadata;
    private boolean ppgSignalSeen;
    private volatile boolean recording;
    private boolean stopping;
    private long pendingStopNs;
    private long sessionStartNs;
    private long protocolStartElapsedMs;
    private long protocolStoppedElapsedMs;
    private int lastProtocolStage = -1;
    private PowerManager.WakeLock protocolWakeLock;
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

    private final Runnable stopTimeout = () -> io.execute(() -> finishStop("Watch stop/transfer acknowledgement timed out"));

    private final Runnable liveTicker = new Runnable() {
        @Override public void run() {
            if (destroyed || !liveActive()) return;
            io.execute(() -> {
                if (monitor == null) return;
                publishLive(monitor.tick());
                if (!destroyed) handler.postDelayed(this, 1000L);
            });
        }
    };

    private final Runnable stateTicker = new Runnable() {
        @Override
        public void run() {
            io.execute(() -> {
                advanceProtocol();
                broadcastState();
            });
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

    public static void receiveLiveMessage(String node, String path, byte[] data) {
        RecordingForegroundService service = liveService;
        if (service == null || !service.liveActive()) return;
        try {
            service.io.execute(() -> {
                if (service.monitor != null) service.publishLive(service.monitor.receive(node, path, data));
            });
        } catch (RejectedExecutionException ignored) {
            // The service was stopped while the last packet was in flight.
        }
    }

    public static LiveMonitor.State liveState() {
        RecordingForegroundService service = liveService;
        return service == null ? null : service.liveState;
    }

    private boolean liveActive() {
        LiveMonitor.State state = liveState;
        return state != null && state.active();
    }

    public static void receiveWearFile(Context context, String sessionId, String fileName, long byteCount) {
        RecordingForegroundService service = liveService;
        if (service != null) {
            service.io.execute(() -> {
                service.statusText = "Received durable " + fileName + " (" + byteCount + " bytes)";
                service.runAuditIfReady(sessionId);
                service.exportClosedSession(sessionId);
                service.broadcastState();
            });
        } else {
            runAuditIfReady(context, sessionId);
            File folder = sessionFolder(context, sessionId);
            if (new File(folder, ".session_closed").isFile()) {
                try {
                    PublicSessionExporter.exportSession(context, folder);
                } catch (Exception ignored) {
                    // The app-private copy remains available for Export saved sessions.
                }
            }
        }
    }

    public static void receiveWearFileError(Context context, String sessionId, String message) {
        RecordingForegroundService service = liveService;
        if (service != null) {
            service.io.execute(() -> {
                service.warn(message);
                service.statusText = message;
                service.broadcastState();
            });
        }
        try (FileWriter writer = new FileWriter(new File(sessionFolder(context, sessionId),
                "watch_transfer_error.txt"), false)) {
            writer.write(message + "\n");
        } catch (Exception ignored) {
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
        } else if (ACTION_LIVE_START.equals(action)) {
            boolean tiny = intent.getBooleanExtra(EXTRA_TINY, false);
            io.execute(() -> startLive(tiny));
        } else if (ACTION_LIVE_STOP.equals(action)) {
            io.execute(this::stopLive);
        } else if (ACTION_LIVE_MODE.equals(action)) {
            boolean tiny = intent.getBooleanExtra(EXTRA_TINY, false);
            io.execute(() -> {
                if (monitor != null) publishLive(monitor.setMode(tiny));
            });
        } else if (ACTION_STOP.equals(action)) {
            io.execute(this::stopRecording);
        } else if (ACTION_EVENT.equals(action)) {
            String label = intent.getStringExtra(EXTRA_LABEL);
            io.execute(() -> writeEvent(label == null ? "Custom" : label));
        } else if (ACTION_EXPORT.equals(action)) {
            io.execute(this::exportNow);
        } else if (ACTION_VALIDATE.equals(action)) {
            io.execute(() -> {
                if (metadata == null) {
                    statusText = "No session is available for pilot validation";
                } else {
                    runAudit(metadata.sessionId);
                }
                broadcastState();
            });
        } else if (ACTION_REFRESH.equals(action)) {
            io.execute(this::broadcastState);
        } else if (ACTION_CONNECT_POLAR.equals(action)) {
            io.execute(() -> {
                polarRecorder.connect(this);
                broadcastState();
            });
        }
        return ACTION_LIVE_START.equals(action) || liveActive() ? START_NOT_STICKY : START_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onDestroy() {
        destroyed = true;
        liveService = null;
        handler.removeCallbacks(stateTicker);
        handler.removeCallbacks(liveTicker);
        handler.removeCallbacks(stopTimeout);
        releaseProtocolWakeLock();
        io.execute(() -> {
            if (monitor != null) monitor.close();
            closeActiveObjects();
        });
        io.shutdown();
        wearCommandClient.shutdown();
        super.onDestroy();
    }

    private void startRecording() {
        if (liveActive()) {
            statusText = "Stop live heart rate before recording";
            // A recording request may arrive via startForegroundService while live already owns it.
            broadcastState();
            return;
        }
        if (recording) {
            return;
        }
        try {
            sessionStartNs = System.currentTimeMillis() * 1_000_000L;
            protocolStartElapsedMs = SystemClock.elapsedRealtime();
            protocolStoppedElapsedMs = 0L;
            lastProtocolStage = -1;
            lastCuedStage = -1;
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
            stopping = false;
            Log.i(TAG, "Started " + sessionId);
            statusText = "Recording " + sessionId;
            startForeground(NOTIFICATION_ID, notification(statusText));
            writer.appendEvent(sessionStartNs, "start_recording", "start_recording");
            protocolWakeLock = getSystemService(PowerManager.class).newWakeLock(
                    PowerManager.PARTIAL_WAKE_LOCK, "ResearchLogger:ProtocolCues");
            protocolWakeLock.acquire(31 * 60_000L);
            advanceProtocol();

            JSONObject payload = new JSONObject()
                    .put("session_id", sessionId)
                    .put("session_start_epoch_ns", sessionStartNs);
            wearCommandClient.sendControl("start", payload.toString());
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
            releaseProtocolWakeLock();
            broadcastState();
        }
    }

    private void startLive(boolean tiny) {
        if (monitor != null) return;
        if (recording || stopping) {
            publishLive(new LiveMonitor.State(false, tiny, "Research recording in progress", 0, Float.NaN, 0));
            return;
        }
        try {
            Notification notification = liveNotification();
            if (Build.VERSION.SDK_INT >= 34) {
                startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE);
            } else {
                startForeground(NOTIFICATION_ID, notification);
            }
            monitor = new LiveMonitor(this, tiny);
            publishLive(new LiveMonitor.State(true, tiny, "Connecting to watch", 0, Float.NaN, 0));
            handler.post(liveTicker);
        } catch (IllegalStateException | SecurityException e) {
            Log.w(TAG, "Cannot start live heart rate", e);
            publishLive(new LiveMonitor.State(false, tiny, "Allow nearby devices and try again", 0, Float.NaN, 0));
        }
    }

    private void stopLive() {
        if (monitor == null) return;
        boolean tiny = liveState.tiny();
        monitor.close();
        monitor = null;
        handler.removeCallbacks(liveTicker);
        stopForeground(STOP_FOREGROUND_REMOVE);
        publishLive(new LiveMonitor.State(false, tiny, "Ready to start", 0, Float.NaN, 0));
    }

    private void publishLive(LiveMonitor.State state) {
        if (state.equals(liveState)) return;
        liveState = state;
        sendBroadcast(new Intent(ACTION_LIVE_STATE).setPackage(getPackageName()));
    }

    private Notification liveNotification() {
        int immutable = PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE;
        PendingIntent open = PendingIntent.getActivity(this, 2,
                new Intent(this, LiveHeartRateActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), immutable);
        PendingIntent stop = PendingIntent.getService(this, 3, command(this, ACTION_LIVE_STOP), immutable);
        return new Notification.Builder(this, LIVE_CHANNEL)
                .setContentTitle("Live heart rate")
                .setContentText("Listening for watch PPG")
                .setSmallIcon(android.R.drawable.ic_media_play)
                .setContentIntent(open)
                .addAction(new Notification.Action.Builder(null, "Stop", stop).build())
                .setOngoing(true)
                .build();
    }

    private void stopRecording() {
        if (!recording || stopping) {
            return;
        }
        pendingStopNs = System.currentTimeMillis() * 1_000_000L;
        stopping = true;
        protocolStoppedElapsedMs = SystemClock.elapsedRealtime() - protocolStartElapsedMs;
        releaseProtocolWakeLock();
        Log.i(TAG, "Stop requested " + (metadata == null ? "unknown" : metadata.sessionId));
        wearCommandClient.sendControl("stop", metadata == null ? "" : metadata.sessionId);
        polarRecorder.stop();
        polarStatus = polarRecorder.getConnectionStatus();
        writer.appendEvent(pendingStopNs, "stop_requested", "stop_requested");
        statusText = "Stopping: waiting for durable watch files";
        handler.removeCallbacks(stopTimeout);
        handler.postDelayed(stopTimeout, 30_000L);
        broadcastState();
    }

    private void finishStop(String warning) {
        if (!recording) return;
        if (warning != null && !warning.isEmpty()) warn(warning);
        recording = false;
        stopping = false;
        Log.i(TAG, "Stopped " + (metadata == null ? "unknown" : metadata.sessionId));
        handler.removeCallbacks(stopTimeout);
        long stopNs = pendingStopNs > 0L ? pendingStopNs : System.currentTimeMillis() * 1_000_000L;
        flushImuBuffer(Integer.MAX_VALUE);
        writer.appendEvent(stopNs, "stop_recording", "stop_recording");
        validateAndWriteMetadata(stopNs);
        writer.flush();
        writer.close();
        try {
            new File(writer.getFolder(), ".session_closed").createNewFile();
        } catch (Exception e) {
            warn("Could not mark session closed: " + clean(e));
        }
        runAuditIfReady(metadata.sessionId);
        exportClosedSession(metadata.sessionId);
        stopForeground(STOP_FOREGROUND_REMOVE);
        broadcastState();
    }

    private void exportNow() {
        int exported = 0;
        int failed = 0;
        try {
            File base = PublicSessionExporter.privateSessionsFolder(this);
            File[] sessions = base.listFiles(File::isDirectory);
            if (sessions != null) {
                for (File session : sessions) {
                    if (!new File(session, ".session_closed").isFile()) continue;
                    if (recording && metadata != null
                            && session.getName().equals(metadata.sessionId)) continue;
                    try {
                        PublicSessionExporter.exportSession(this, session);
                        exported++;
                    } catch (Exception e) {
                        failed++;
                        warn("Export failed for " + session.getName() + ": " + clean(e));
                    }
                }
            }
            statusText = "Exported " + exported + " session(s) to "
                    + PublicSessionExporter.DISPLAY_FOLDER
                    + (failed == 0 ? "" : "; " + failed + " failed");
        } catch (Exception e) {
            statusText = "Export failed: " + clean(e);
        }
        broadcastState();
    }

    private void exportClosedSession(String sessionId) {
        File folder = sessionFolder(this, sessionId);
        if (!new File(folder, ".session_closed").isFile()) return;
        try {
            statusText = "Saved: " + PublicSessionExporter.exportSession(this, folder);
        } catch (Exception e) {
            warn("Public export failed: " + clean(e));
            statusText = "Session kept in app storage; use Export saved sessions: " + clean(e);
        }
    }

    private void writeEvent(String label) {
        if (!recording || writer == null) {
            statusText = "Start recording before writing events";
            broadcastState();
            return;
        }
        long timestampNs = System.currentTimeMillis() * 1_000_000L;
        writer.appendEvent(timestampNs, "marker", label);
        statusText = "Event: " + label;
        broadcastState();
    }

    // Timed annotations only: sensor capture, sample timestamps and export remain unchanged.
    private void advanceProtocol() {
        if (!recording || stopping || writer == null) return;
        int currentStage = ProtocolPlan.stage(protocolElapsedMs());
        while (lastProtocolStage < currentStage) {
            int stage = ++lastProtocolStage;
            long boundaryNs = sessionStartNs + stage * ProtocolPlan.STAGE_MS * 1_000_000L;
            writer.appendEvent(boundaryNs, stage == ProtocolPlan.COUNT ? "protocol_complete" : "marker",
                    stage == ProtocolPlan.COUNT ? "PROTOCOL_COMPLETE" : ProtocolPlan.marker(stage));
        }
        if (currentStage != lastCuedStage) {
            lastCuedStage = currentStage;
            ProtocolCue.vibrate(this);
            getSystemService(NotificationManager.class).notify(NOTIFICATION_ID,
                    notification(ProtocolPlan.title(currentStage) + " · " + ProtocolPlan.instruction(currentStage)));
            if (currentStage == ProtocolPlan.COUNT) releaseProtocolWakeLock();
        }
    }

    private int lastCuedStage = -1;

    private long protocolElapsedMs() {
        if (metadata == null) return 0L;
        return recording && !stopping ? Math.max(0L, SystemClock.elapsedRealtime() - protocolStartElapsedMs)
                : protocolStoppedElapsedMs;
    }

    private void releaseProtocolWakeLock() {
        if (protocolWakeLock != null && protocolWakeLock.isHeld()) protocolWakeLock.release();
        protocolWakeLock = null;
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
            readWatchStatus(payload);
            if (watchStatus.equals(payload) && !payload.isEmpty()) {
                watchStatus = "Watch stopped";
            }
            if (stopping) finishStop(null);
        }
        if (!WearProtocol.WATCH_PPG_BATCH.equals(path)
                && !WearProtocol.WATCH_IMU_BATCH.equals(path)) broadcastState();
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
            long timestampNs = parseLong(cells[0]);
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
            if (ppg != 0) ppgSignalSeen = true;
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
                    parseLong(cells[0]),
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
        long timestampNs = rawTimestampNs;
        if (timestampNs <= lastEcgNs) {
            metadata.ecgMonotonic = false;
            warn("Dropped non-monotonic or duplicate ECG sample");
            return;
        }
        if (firstEcgNs == 0L) {
            firstEcgNs = timestampNs;
            polarStatus = "ECG samples arriving";
        }
        lastEcgNs = timestampNs;
        if (metadata.polarDeviceId == null) {
            metadata.polarDeviceId = polarRecorder.getConnectedDeviceId();
        }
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
            if (polarRecorder.getConnectedDeviceId() != null) {
                metadata.polarDeviceId = polarRecorder.getConnectedDeviceId();
            }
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
        ppgSignalSeen = false;
        imuBuffer.clear();
        pendingStopNs = 0L;
        firstPpgNs = firstImuNs = firstEcgNs = 0L;
        lastPpgNs = lastImuNs = lastEcgNs = 0L;
        polarAnchorNs = 0L;
        watchStatus = "Starting watch";
        polarStatus = polarRecorder.getConnectionStatus();
    }

    private void closeActiveObjects() {
        if (polarRecorder != null) {
            polarRecorder.shutdown();
        }
        if (writer != null) {
            writer.close();
        }
    }

    private String collectionStatus() {
        if (stopping) return "Stopping";
        if (!recording || metadata == null) return "Not recording";
        String pending = "";
        if (!ppgSignalSeen) pending += " PPG";
        if (metadata.imuCount == 0L) pending += " IMU";
        if (metadata.ecgCount == 0L) pending += " ECG";
        return pending.isEmpty() ? "Received all three streams"
                : "Session running; waiting for" + pending;
    }

    private void broadcastState() {
        if (metadata != null && recording) {
            long nowNs = System.currentTimeMillis() * 1_000_000L;
            long elapsedNs = Math.max(1L, nowNs - sessionStartNs);
            metadata.ppgHz = hz(metadata.ppgCount, firstPpgNs, lastPpgNs, elapsedNs);
            metadata.imuHz = hz(metadata.imuCount, firstImuNs, lastImuNs, elapsedNs);
            metadata.ecgHz = hz(metadata.ecgCount, firstEcgNs, lastEcgNs, elapsedNs);
        }
        String liveWatchStatus = liveWatchStatus();
        Intent intent = new Intent(ACTION_STATE);
        intent.setPackage(getPackageName());
        intent.putExtra("recording", recording);
        intent.putExtra("session_id", metadata == null ? "" : metadata.sessionId);
        intent.putExtra("protocol_elapsed_ms", protocolElapsedMs());
        intent.putExtra("protocol_stage", metadata == null ? -1 : ProtocolPlan.stage(protocolElapsedMs()));
        intent.putExtra("stopping", stopping);
        intent.putExtra("status", statusText);
        intent.putExtra("collection_status", collectionStatus());
        intent.putExtra("watch", liveWatchStatus);
        intent.putExtra("polar", polarStatus);
        intent.putExtra("elapsed_ms", recording ? (System.currentTimeMillis() * 1_000_000L - sessionStartNs) / 1_000_000L : 0L);
        intent.putExtra("ppg_count", metadata == null ? 0L : metadata.ppgCount);
        intent.putExtra("imu_count", metadata == null ? 0L : metadata.imuCount);
        intent.putExtra("ecg_count", metadata == null ? 0L : metadata.ecgCount);
        intent.putExtra("ppg_signal_seen", ppgSignalSeen);
        intent.putExtra("ppg_hz", metadata == null ? 0.0 : metadata.ppgHz);
        intent.putExtra("imu_hz", metadata == null ? 0.0 : metadata.imuHz);
        intent.putExtra("ecg_hz", metadata == null ? 0.0 : metadata.ecgHz);
        intent.putExtra("folder", PublicSessionExporter.DISPLAY_FOLDER);
        sendBroadcast(intent);
        pushStateToWatch(liveWatchStatus);
    }

    /**
     * The cached watchStatus field only changes when a message arrives from the watch, so it can
     * keep showing the "not connected" default long after the watch actually reconnects with
     * nothing new to report. Cross-check it against the Wearable Data Layer's own live node list
     * instead of trusting the cache blindly.
     */
    private String liveWatchStatus() {
        boolean connected;
        try {
            List<Node> nodes = Tasks.await(Wearable.getNodeClient(this).getConnectedNodes(), 3, TimeUnit.SECONDS);
            connected = !nodes.isEmpty();
        } catch (Exception e) {
            connected = false;
        }
        if (!connected) {
            return "Not connected";
        }
        return watchStatus.toLowerCase(java.util.Locale.US).contains("not connected") ? "Connected" : watchStatus;
    }

    private void pushStateToWatch(String liveWatchStatus) {
        try {
            JSONObject json = new JSONObject();
            json.put("recording", recording);
            json.put("stopping", stopping);
            json.put("session_id", metadata == null ? "" : metadata.sessionId);
            json.put("protocol_elapsed_ms", protocolElapsedMs());
            json.put("protocol_stage", metadata == null ? -1 : ProtocolPlan.stage(protocolElapsedMs()));
            json.put("status", statusText);
            json.put("collection_status", collectionStatus());
            json.put("watch", liveWatchStatus);
            json.put("polar", polarStatus);
            json.put("elapsed_ms", recording ? (System.currentTimeMillis() * 1_000_000L - sessionStartNs) / 1_000_000L : 0L);
            json.put("ppg_count", metadata == null ? 0L : metadata.ppgCount);
            json.put("imu_count", metadata == null ? 0L : metadata.imuCount);
            json.put("ecg_count", metadata == null ? 0L : metadata.ecgCount);
            json.put("ppg_hz", metadata == null ? 0.0 : metadata.ppgHz);
            json.put("imu_hz", metadata == null ? 0.0 : metadata.imuHz);
            json.put("ecg_hz", metadata == null ? 0.0 : metadata.ecgHz);
            wearCommandClient.send(WearProtocol.PHONE_STATE, json.toString());
        } catch (Exception ignored) {
        }
    }

    private void runAuditIfReady(String sessionId) {
        runAuditIfReady(this, sessionId);
        File result = new File(sessionFolder(this, sessionId), "pilot_validation.json");
        if (result.isFile()) runAudit(sessionId);
    }

    private static void runAuditIfReady(Context context, String sessionId) {
        File folder = sessionFolder(context, sessionId);
        if (!new File(folder, ".watch_ppg_received").isFile()
                || !new File(folder, ".watch_imu_received").isFile()) return;
        try {
            SessionAudit.Result audit = SessionAudit.evaluate(folder);
            audit.writeJson(new File(folder, "pilot_validation.json"));
            reconcileDurableWatchMetadata(folder, audit);
        } catch (Exception ignored) {
        }
    }

    private void runAudit(String sessionId) {
        File folder = sessionFolder(this, sessionId);
        try {
            SessionAudit.Result audit = SessionAudit.evaluate(folder);
            audit.writeJson(new File(folder, "pilot_validation.json"));
            reconcileDurableWatchMetadata(folder, audit);
            statusText = "Pilot validation: " + audit.summary();
        } catch (Exception e) {
            statusText = "Pilot validation failed to run: " + clean(e);
        }
    }

    private static void reconcileDurableWatchMetadata(File folder, SessionAudit.Result audit) {
        File metadataFile = new File(folder, "metadata.json");
        if (!metadataFile.isFile() || !audit.finalTransferComplete) return;
        File temporary = new File(folder, ".metadata_reconciled.tmp");
        try {
            JSONObject json = new JSONObject(new String(
                    Files.readAllBytes(metadataFile.toPath()), StandardCharsets.UTF_8));
            JSONObject counts = json.optJSONObject("sample_counts");
            JSONObject rates = json.optJSONObject("effective_hz");
            JSONObject monotonic = json.optJSONObject("monotonic");
            if (counts == null || rates == null || monotonic == null) return;
            counts.put("watch_ppg", audit.ppg.rows);
            counts.put("watch_imu", audit.imu.rows);
            rates.put("watch_ppg", audit.ppg.hz());
            rates.put("watch_imu", audit.imu.hz());
            monotonic.put("watch_ppg", audit.ppg.monotonic);
            monotonic.put("watch_imu", audit.imu.monotonic);
            json.put("watch_counts_from_durable_files", true);
            Files.write(temporary.toPath(),
                    (json.toString(2) + "\n").getBytes(StandardCharsets.UTF_8));
            Files.move(temporary.toPath(), metadataFile.toPath(), StandardCopyOption.REPLACE_EXISTING);
        } catch (Exception e) {
            Log.e(TAG, "Could not reconcile metadata with durable watch files", e);
            temporary.delete();
        }
    }

    private static File sessionFolder(Context context, String sessionId) {
        File base = new File(context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS), "sessions");
        return new File(base, sessionId == null ? "unknown"
                : sessionId.replaceAll("[^A-Za-z0-9_.-]", "_"));
    }

    private void createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationChannel channel = new NotificationChannel(
                    CHANNEL_ID,
                    "Research recording",
                    NotificationManager.IMPORTANCE_LOW);
            getSystemService(NotificationManager.class).createNotificationChannel(channel);
            getSystemService(NotificationManager.class).createNotificationChannel(new NotificationChannel(
                    LIVE_CHANNEL, "Live heart rate", NotificationManager.IMPORTANCE_LOW));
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
