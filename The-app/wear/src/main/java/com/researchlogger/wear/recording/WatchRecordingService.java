package com.researchlogger.wear.recording;

import android.Manifest;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.os.Build;
import android.os.IBinder;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;
import android.util.Log;

import com.researchlogger.wear.comm.PhoneMessageClient;
import com.researchlogger.wear.protocol.WearProtocol;
import com.samsung.android.service.health.tracking.ConnectionListener;
import com.samsung.android.service.health.tracking.HealthTracker;
import com.samsung.android.service.health.tracking.HealthTrackerException;
import com.samsung.android.service.health.tracking.HealthTrackingService;
import com.samsung.android.service.health.tracking.data.DataPoint;
import com.samsung.android.service.health.tracking.data.HealthTrackerType;
import com.samsung.android.service.health.tracking.data.PpgType;
import com.samsung.android.service.health.tracking.data.ValueKey;

import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.Executors;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

public final class WatchRecordingService extends Service implements SensorEventListener {
    public static final String ACTION_START = "com.researchlogger.watch.START";
    public static final String ACTION_STOP = "com.researchlogger.watch.STOP";
    public static final String ACTION_STATUS = "com.researchlogger.watch.STATUS";
    public static final String ACTION_LIVE_START = "com.researchlogger.watch.LIVE_START";
    public static final String ACTION_LIVE_STOP = "com.researchlogger.watch.LIVE_STOP";
    public static final String EXTRA_PHONE_NODE = "phone_node";
    public static final String ACTION_PHONE_STATE = "com.researchlogger.watch.PHONE_STATE";
    public static final String EXTRA_STATE_JSON = "state_json";
    public static final String EXTRA_SESSION_ID = "session_id";
    public static final String EXTRA_START_EPOCH_NS = "session_start_epoch_ns";

    private static final String TAG = "ResearchLoggerWatch";
    private static final String CHANNEL_ID = "watch_recording";
    private static final int NOTIFICATION_ID = 43;
    private static final int ACCEL_PERIOD_US = 40_000;
    private static final String ADDITIONAL_HEALTH_PERMISSION =
            "com.samsung.android.hardware.sensormanager.permission.READ_ADDITIONAL_HEALTH_DATA";
    private static final int PPG_ZERO_WARNING_SAMPLES = 50;
    private static final int PPG_ZERO_RECONNECT_SAMPLES = 125;
    private static final long PPG_STALL_MS = 30_000L;
    private static final long LIVE_LEASE_MS = 45_000L;
    private static volatile WatchRecordingService instance;

    private final Object bufferLock = new Object();
    private final StringBuilder ppgRows = new StringBuilder();
    private final StringBuilder imuRows = new StringBuilder();
    private final ScheduledExecutorService executor = Executors.newSingleThreadScheduledExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private PhoneMessageClient phoneClient;
    private SensorManager sensorManager;
    private Sensor accelerometer;
    private HealthTrackingService healthService;
    private HealthTracker ppgTracker;
    private PowerManager.WakeLock wakeLock;
    private volatile boolean recording;
    private volatile boolean stopping;
    private volatile String liveNode;
    private volatile long liveLease;
    private String sessionId;
    private long sessionStartEpochNs;
    private long sensorToEpochOffsetNs;
    private long startElapsedNs;
    private long ppgCount;
    private long imuCount;
    private long lastPpgElapsedNs;
    private long lastImuElapsedNs;
    private volatile long lastPpgProgressMs;
    private volatile long lastSamsungReconnectMs;
    private volatile boolean samsungReconnectScheduled;
    private WatchSessionWriter sessionWriter;
    private volatile CountDownLatch ppgFlushLatch;
    private long consecutiveZeroPpg;
    private long nonzeroPpgCount;
    private int lastGreenStatus = Integer.MIN_VALUE;
    private boolean flatPpgWarningSent;
    private volatile boolean useLegacyGreenTracker;

    public static Intent command(Context context, String action) {
        return new Intent(context, WatchRecordingService.class).setAction(action);
    }

    public static boolean isRunning() {
        WatchRecordingService service = instance;
        return service != null && service.recording;
    }

    public static boolean isLiveStreaming() {
        WatchRecordingService service = instance;
        return service != null && service.recording && service.liveNode != null;
    }

    @Override
    public void onCreate() {
        super.onCreate();
        instance = this;
        phoneClient = new PhoneMessageClient(this);
        sensorManager = getSystemService(SensorManager.class);
        accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        createNotificationChannel();
        executor.scheduleWithFixedDelay(this::flushBuffers, 1L, 1L, TimeUnit.SECONDS);
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? null : intent.getAction();
        if (ACTION_START.equals(action)) {
            startRecording(intent);
        } else if (ACTION_LIVE_START.equals(action)) {
            renewLive(intent);
        } else if (ACTION_LIVE_STOP.equals(action) && matchesLive(intent)) {
            stopLive();
        } else if (ACTION_STOP.equals(action) && liveNode == null) {
            stopRecording();
        } else if (ACTION_STATUS.equals(action)) {
            sendStatus("Watch service status");
        }
        return liveNode == null ? START_STICKY : START_NOT_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onDestroy() {
        instance = null;
        if (recording && !stopping) {
            recording = false;
            stopSamsungPpg();
            if (sensorManager != null) sensorManager.unregisterListener(this);
            if (sessionWriter != null) sessionWriter.close();
            releaseWakeLock();
        }
        executor.shutdownNow();
        phoneClient.shutdown();
        super.onDestroy();
    }

    private void startRecording(Intent intent) {
        if (recording || stopping) {
            return;
        }
        boolean live = liveNode != null;
        sessionId = intent.getStringExtra(EXTRA_SESSION_ID);
        String ppgPermission = Build.VERSION.SDK_INT >= 36
                ? ADDITIONAL_HEALTH_PERMISSION : Manifest.permission.BODY_SENSORS;
        if (checkSelfPermission(ppgPermission) != PackageManager.PERMISSION_GRANTED) {
            sendError("Watch PPG permission missing: " + ppgPermission
                    + ". Open Research Logger on the watch and grant the sensor permission.");
            if (live) stopSelf();
            return;
        }
        if (sessionId == null || sessionId.trim().isEmpty()) {
            sessionId = "session_" + System.currentTimeMillis();
        }
        sessionStartEpochNs = intent == null ? 0L : intent.getLongExtra(EXTRA_START_EPOCH_NS, 0L);
        if (sessionStartEpochNs <= 0L) {
            sessionStartEpochNs = System.currentTimeMillis() * 1_000_000L;
        }
        sensorToEpochOffsetNs = System.currentTimeMillis() * 1_000_000L - SystemClock.elapsedRealtimeNanos();
        if (!live) {
            try {
                sessionWriter = new WatchSessionWriter(this, sessionId, sessionStartEpochNs);
                sessionWriter.open();
            } catch (Exception e) {
                sendError("Watch durable storage could not start: " + clean(e));
                return;
            }
        }
        recording = true;
        stopping = false;
        ppgCount = 0L;
        consecutiveZeroPpg = 0L;
        nonzeroPpgCount = 0L;
        lastGreenStatus = Integer.MIN_VALUE;
        flatPpgWarningSent = false;
        // The green-only tracker yields real samples on the tested Galaxy Watch.
        // Continuous GREEN returned startup zeros and added a failed startup cycle.
        useLegacyGreenTracker = true;
        imuCount = 0L;
        lastPpgElapsedNs = 0L;
        lastImuElapsedNs = 0L;
        lastPpgProgressMs = SystemClock.elapsedRealtime();
        lastSamsungReconnectMs = 0L;
        samsungReconnectScheduled = false;
        startElapsedNs = SystemClock.elapsedRealtimeNanos();
        if (live) {
            try {
                if (Build.VERSION.SDK_INT >= 34) {
                    startForeground(NOTIFICATION_ID, notification("Streaming heart-rate signal"),
                            android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_HEALTH);
                } else {
                    startForeground(NOTIFICATION_ID, notification("Streaming heart-rate signal"));
                }
            } catch (IllegalStateException | SecurityException e) {
                recording = false;
                sendLive(liveNode, WearProtocol.LIVE_ERROR, sessionId, "Open Research Logger on the watch");
                stopSelf();
                return;
            }
        } else {
            startForeground(NOTIFICATION_ID, notification("Recording green PPG and accelerometer"));
        }
        acquireWakeLock();
        if (!live) startAccelerometer();
        startSamsungGreenPpg();
        if (!live) phoneClient.sendStatus(WearProtocol.WATCH_STARTED,
                "Watch session started; awaiting PPG batch (about 12 seconds on tested watch)",
                true, ppgCount, imuCount);
    }

    private boolean matchesLive(Intent intent) {
        return liveNode != null && liveNode.equals(intent.getStringExtra(EXTRA_PHONE_NODE))
                && sessionId.equals(intent.getStringExtra(EXTRA_SESSION_ID));
    }

    private void renewLive(Intent intent) {
        long expires = SystemClock.elapsedRealtime() + LIVE_LEASE_MS;
        if (recording || stopping) {
            if (matchesLive(intent) && !stopping) liveLease = expires;
            else sendLive(intent.getStringExtra(EXTRA_PHONE_NODE), WearProtocol.LIVE_ERROR,
                    intent.getStringExtra(EXTRA_SESSION_ID), "Watch is busy");
            return;
        }
        liveLease = expires;
        liveNode = intent.getStringExtra(EXTRA_PHONE_NODE);
        startRecording(intent);
    }

    private void stopLive() {
        if (!recording || stopping) return;
        stopping = true;
        recording = false;
        stopSamsungPpg();
        releaseWakeLock();
        stopForeground(STOP_FOREGROUND_REMOVE);
        stopSelf();
    }

    private void sendLive(String node, String path, String session, String body) {
        if (node == null) return;
        com.google.android.gms.wearable.Wearable.getMessageClient(this).sendMessage(node, path,
                (session + "\n" + body).getBytes(java.nio.charset.StandardCharsets.UTF_8))
                .addOnFailureListener(e -> Log.d(TAG, "Live watch message failed", e));
    }

    private void stopRecording() {
        if (!recording || stopping) {
            return;
        }
        stopping = true;
        phoneClient.sendStatus(WearProtocol.WATCH_STATUS,
                "Stopping and finalizing durable watch files", true, ppgCount, imuCount);
        executor.execute(this::finalizeRecording);
    }

    private void finalizeRecording() {
        CountDownLatch latch = new CountDownLatch(1);
        ppgFlushLatch = latch;
        try {
            if (ppgTracker != null && ppgTracker.flush()) {
                latch.await(5L, TimeUnit.SECONDS);
            }
        } catch (Exception e) {
            sendError("Final PPG flush warning: " + clean(e));
        } finally {
            ppgFlushLatch = null;
        }
        recording = false;
        flushBuffers();
        stopSamsungPpg();
        sensorManager.unregisterListener(this);
        releaseWakeLock();
        if (sessionWriter != null) {
            sessionWriter.flush();
            sessionWriter.close();
            WatchSessionWriter finalized = sessionWriter;
            phoneClient.sendFinalFiles(sessionId, finalized.getPpgFile(), finalized.getImuFile(),
                    (success, detail) -> {
                        phoneClient.sendStatus(WearProtocol.WATCH_DONE, detail, false, ppgCount, imuCount);
                        mainHandler.postDelayed(() -> {
                            stopForeground(STOP_FOREGROUND_REMOVE);
                            stopSelf();
                        }, 1500L);
                    });
        } else {
            phoneClient.sendStatus(WearProtocol.WATCH_DONE,
                    "Watch stopped without durable files", false, ppgCount, imuCount);
            mainHandler.postDelayed(() -> {
                stopForeground(STOP_FOREGROUND_REMOVE);
                stopSelf();
            }, 1500L);
        }
    }

    private void startAccelerometer() {
        if (accelerometer == null) {
            sendError("Watch accelerometer unavailable");
            return;
        }
        boolean registered = sensorManager.registerListener(this, accelerometer, ACCEL_PERIOD_US, ACCEL_PERIOD_US);
        if (!registered) {
            sendError("Watch accelerometer listener registration failed");
        }
    }

    private void startSamsungGreenPpg() {
        try {
            healthService = new HealthTrackingService(new ConnectionListener() {
                @Override
                public void onConnectionSuccess() {
                    try {
                        List<HealthTrackerType> supported = healthService.getTrackingCapability().getSupportHealthTrackerTypes();
                        Log.i(TAG, "Supported Samsung trackers: " + supported);
                        if (useLegacyGreenTracker && !supported.contains(HealthTrackerType.PPG_GREEN)) {
                            useLegacyGreenTracker = false;
                        }
                        HealthTrackerType trackerType = useLegacyGreenTracker
                                ? HealthTrackerType.PPG_GREEN : HealthTrackerType.PPG_CONTINUOUS;
                        if (!supported.contains(trackerType)) {
                            sendError("Green PPG unavailable: " + trackerType + " is not supported on this watch");
                            return;
                        }
                        ppgTracker = useLegacyGreenTracker
                                ? healthService.getHealthTracker(HealthTrackerType.PPG_GREEN)
                                : healthService.getHealthTracker(HealthTrackerType.PPG_CONTINUOUS,
                                        Collections.singleton(PpgType.GREEN));
                        Log.i(TAG, "Starting Samsung tracker " + trackerType);
                        ppgTracker.setEventListener(ppgListener);
                    } catch (Exception e) {
                        sendError("Green PPG unavailable: " + clean(e));
                    }
                }

                @Override
                public void onConnectionEnded() {
                    if (recording) {
                        requestSamsungReconnect("Samsung Health Sensor SDK connection ended");
                    }
                }

                @Override
                public void onConnectionFailed(HealthTrackerException e) {
                    requestSamsungReconnect("Samsung Health Sensor SDK connection failed: " + clean(e));
                }
            }, getApplicationContext());
            healthService.connectService();
        } catch (Throwable t) {
            sendError("Samsung Health Sensor SDK unavailable: " + clean(t));
        }
    }

    private final HealthTracker.TrackerEventListener ppgListener = new HealthTracker.TrackerEventListener() {
        @Override
        public void onDataReceived(List<DataPoint> dataPoints) {
            long callbackGapMs = SystemClock.elapsedRealtime() - lastPpgProgressMs;
            if (!dataPoints.isEmpty() && callbackGapMs > 5_000L) {
                Log.i(TAG, "Samsung PPG callback after " + callbackGapMs + " ms; batch="
                        + dataPoints.size() + ", tracker="
                        + (useLegacyGreenTracker ? "PPG_GREEN" : "PPG_CONTINUOUS"));
            }
            for (DataPoint point : dataPoints) {
                if (!recording) {
                    return;
                }
                Integer green = readGreen(point);
                if (green == null) {
                    sendError("Green PPG unavailable in Samsung data point");
                    continue;
                }
                Integer greenStatus = readGreenStatus(point);
                if (ppgCount == 0L) {
                    Log.i(TAG, "First Samsung PPG sample: tracker="
                            + (useLegacyGreenTracker ? "PPG_GREEN" : "PPG_CONTINUOUS")
                            + ", green=" + green
                            + ", status=" + (greenStatus == null ? "unavailable" : greenStatus));
                }
                if (greenStatus != null && greenStatus != lastGreenStatus) {
                    lastGreenStatus = greenStatus;
                    if (greenStatus != 0) {
                        sendError("Samsung green PPG status " + greenStatus
                                + " (sensor busy or unavailable)");
                    }
                }
                long elapsedNs = ppgElapsedNs(point);
                appendPpg(elapsedNs, green);
            }
        }

        @Override
        public void onFlushCompleted() {
            flushBuffers();
            CountDownLatch latch = ppgFlushLatch;
            if (latch != null) latch.countDown();
        }

        @Override
        public void onError(HealthTracker.TrackerError error) {
            requestSamsungReconnect("Green PPG tracker error: " + error.name());
        }
    };

    private Integer readGreen(DataPoint point) {
        Integer value = useLegacyGreenTracker
                ? readPpgValue(point, ValueKey.PpgGreenSet.PPG_GREEN)
                : readPpgValue(point, ValueKey.PpgSet.PPG_GREEN);
        return value != null ? value : readPpgValue(point, useLegacyGreenTracker
                ? ValueKey.PpgSet.PPG_GREEN : ValueKey.PpgGreenSet.PPG_GREEN);
    }

    private Integer readPpgValue(DataPoint point, ValueKey<Integer> key) {
        try {
            return point.getValue(key);
        } catch (Exception e) {
            return null;
        }
    }

    private Integer readGreenStatus(DataPoint point) {
        Integer value = useLegacyGreenTracker
                ? readPpgValue(point, ValueKey.PpgGreenSet.STATUS)
                : readPpgValue(point, ValueKey.PpgSet.GREEN_STATUS);
        return value != null ? value : readPpgValue(point, useLegacyGreenTracker
                ? ValueKey.PpgSet.GREEN_STATUS : ValueKey.PpgGreenSet.STATUS);
    }

    private long ppgElapsedNs(DataPoint point) {
        long candidate;
        try {
            candidate = toEpochNanos(point.getTimestamp());
        } catch (Exception e) {
            candidate = SystemClock.elapsedRealtimeNanos() + sensorToEpochOffsetNs;
        }
        if (candidate <= lastPpgElapsedNs) {
            candidate = lastPpgElapsedNs + 1L;
        }
        lastPpgElapsedNs = candidate;
        return candidate;
    }

    private void appendPpg(long elapsedNs, int green) {
        try {
            if (sessionWriter != null) elapsedNs = sessionWriter.appendPpg(elapsedNs, green);
        } catch (Exception e) {
            sendError("Watch PPG storage failed: " + clean(e));
            stopRecording();
            return;
        }
        synchronized (bufferLock) {
            lastPpgProgressMs = SystemClock.elapsedRealtime();
            ppgRows.append(elapsedNs).append(',').append(green).append('\n');
            ppgCount++;
            if (liveNode == null && ppgCount % 25L == 0L) {
                flushBuffers();
            }
        }
        if (green == 0) {
            consecutiveZeroPpg++;
            if (consecutiveZeroPpg >= PPG_ZERO_WARNING_SAMPLES && !flatPpgWarningSent) {
                flatPpgWarningSent = true;
                sendError("Watch green PPG is zero during sensor startup (Samsung status "
                        + (lastGreenStatus == Integer.MIN_VALUE ? "unavailable" : lastGreenStatus)
                        + "); attempting recovery.");
            }
            if (consecutiveZeroPpg >= PPG_ZERO_RECONNECT_SAMPLES && !useLegacyGreenTracker) {
                useLegacyGreenTracker = true;
                requestSamsungReconnect("Continuous green PPG remained zero; switching to PPG_GREEN");
            }
        } else {
            nonzeroPpgCount++;
            if (nonzeroPpgCount == 1L) {
                sendStatus("Green PPG samples arriving (batched updates)");
            }
            consecutiveZeroPpg = 0L;
            if (flatPpgWarningSent) {
                flatPpgWarningSent = false;
                sendStatus("Green PPG signal recovered (" + nonzeroPpgCount + " nonzero samples)");
            }
        }
    }

    @Override
    public void onSensorChanged(SensorEvent event) {
        if (!recording || event.values.length < 3) {
            return;
        }
        long elapsedNs = event.timestamp + sensorToEpochOffsetNs;
        if (elapsedNs <= lastImuElapsedNs) {
            elapsedNs = lastImuElapsedNs + 1L;
        }
        lastImuElapsedNs = elapsedNs;
        try {
            elapsedNs = sessionWriter.appendImu(elapsedNs, event.values[0], event.values[1], event.values[2]);
        } catch (Exception e) {
            sendError("Watch IMU storage failed: " + clean(e));
            stopRecording();
            return;
        }
        synchronized (bufferLock) {
            imuRows.append(elapsedNs)
                    .append(',').append(String.format(Locale.US, "%f", event.values[0]))
                    .append(',').append(String.format(Locale.US, "%f", event.values[1]))
                    .append(',').append(String.format(Locale.US, "%f", event.values[2]))
                    .append('\n');
            imuCount++;
            if (imuCount % 25L == 0L) {
                flushBuffers();
            }
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {
    }

    private void flushBuffers() {
        String ppg;
        String imu;
        synchronized (bufferLock) {
            ppg = ppgRows.toString();
            imu = imuRows.toString();
            ppgRows.setLength(0);
            imuRows.setLength(0);
        }
        String node = liveNode;
        if (node != null) {
            if (SystemClock.elapsedRealtime() >= liveLease) {
                mainHandler.post(() -> {
                    if (SystemClock.elapsedRealtime() >= liveLease) stopLive();
                });
                return;
            }
            if (recording && !ppg.isEmpty()) sendLive(node, WearProtocol.LIVE_PPG, sessionId, ppg);
        } else if (!ppg.isEmpty()) {
            phoneClient.send(WearProtocol.WATCH_PPG_BATCH, ppg);
        }
        if (!imu.isEmpty()) {
            phoneClient.send(WearProtocol.WATCH_IMU_BATCH, imu);
        }
        if (sessionWriter != null) sessionWriter.flush();
        if (recording && !stopping
                && SystemClock.elapsedRealtime() - lastPpgProgressMs > PPG_STALL_MS) {
            requestSamsungReconnect("Green PPG data stalled for more than 30 seconds");
        }
    }

    private void requestSamsungReconnect(String reason) {
        if (!recording || stopping || samsungReconnectScheduled) return;
        long now = SystemClock.elapsedRealtime();
        if (now - lastSamsungReconnectMs < 10_000L) return;
        samsungReconnectScheduled = true;
        lastSamsungReconnectMs = now;
        sendError(reason + "; reconnect scheduled");
        executor.schedule(() -> {
            try {
                if (recording && !stopping) {
                    stopSamsungPpg();
                    startSamsungGreenPpg();
                    lastPpgProgressMs = SystemClock.elapsedRealtime();
                }
            } finally {
                samsungReconnectScheduled = false;
            }
        }, 2L, TimeUnit.SECONDS);
    }

    private long toEpochNanos(long sensorTimestamp) {
        long nowMs = System.currentTimeMillis();
        if (sensorTimestamp > 100_000_000_000_000_000L) {
            return sensorTimestamp;
        }
        if (sensorTimestamp > 100_000_000_000L
                && Math.abs(sensorTimestamp - nowMs) < 7L * 24L * 60L * 60L * 1000L) {
            return sensorTimestamp * 1_000_000L;
        }
        return sensorTimestamp + sensorToEpochOffsetNs;
    }

    private void stopSamsungPpg() {
        try {
            if (ppgTracker != null) {
                ppgTracker.flush();
                ppgTracker.unsetEventListener();
            }
        } catch (Exception ignored) {
        }
        try {
            if (healthService != null) {
                healthService.disconnectService();
            }
        } catch (Exception ignored) {
        }
        ppgTracker = null;
        healthService = null;
    }

    private void sendStatus(String message) {
        if (liveNode == null) phoneClient.sendStatus(WearProtocol.WATCH_STATUS, message, recording, ppgCount, imuCount);
    }

    private void sendError(String message) {
        Log.e(TAG, message);
        if (liveNode != null) sendLive(liveNode, WearProtocol.LIVE_ERROR, sessionId,
                message.startsWith("Watch PPG permission missing") ? "Allow sensor access on watch" : "Waiting for watch sensor");
        else phoneClient.send(WearProtocol.WATCH_ERROR, message);
    }

    private void acquireWakeLock() {
        try {
            PowerManager powerManager = getSystemService(PowerManager.class);
            wakeLock = powerManager.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "ResearchLogger:Recording");
            wakeLock.acquire(24 * 60 * 60 * 1000L);
        } catch (Exception e) {
            sendError("Wake lock unavailable: " + clean(e));
        }
    }

    private void releaseWakeLock() {
        if (wakeLock != null && wakeLock.isHeld()) {
            wakeLock.release();
        }
        wakeLock = null;
    }

    private void createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationChannel channel = new NotificationChannel(
                    CHANNEL_ID,
                    "Watch recording",
                    NotificationManager.IMPORTANCE_LOW);
            getSystemService(NotificationManager.class).createNotificationChannel(channel);
        }
    }

    private Notification notification(String text) {
        Notification.Builder builder = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
                ? new Notification.Builder(this, CHANNEL_ID)
                : new Notification.Builder(this);
        return builder
                .setContentTitle("Research Logger Watch")
                .setContentText(text)
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setOngoing(recording)
                .build();
    }

    private static String clean(Throwable throwable) {
        String message = throwable.getMessage();
        return message == null ? throwable.getClass().getSimpleName() : message;
    }
}
