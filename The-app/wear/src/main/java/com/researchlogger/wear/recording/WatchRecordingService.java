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
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

public final class WatchRecordingService extends Service implements SensorEventListener {
    public static final String ACTION_START = "com.researchlogger.watch.START";
    public static final String ACTION_STOP = "com.researchlogger.watch.STOP";
    public static final String ACTION_STATUS = "com.researchlogger.watch.STATUS";

    private static final String TAG = "ResearchLoggerWatch";
    private static final String CHANNEL_ID = "watch_recording";
    private static final int NOTIFICATION_ID = 43;
    private static final int ACCEL_PERIOD_US = 40_000;

    private final Object bufferLock = new Object();
    private final StringBuilder ppgRows = new StringBuilder();
    private final StringBuilder imuRows = new StringBuilder();
    private final ScheduledExecutorService executor = Executors.newSingleThreadScheduledExecutor();

    private PhoneMessageClient phoneClient;
    private SensorManager sensorManager;
    private Sensor accelerometer;
    private HealthTrackingService healthService;
    private HealthTracker ppgTracker;
    private PowerManager.WakeLock wakeLock;
    private boolean recording;
    private long startElapsedNs;
    private long startWallMs;
    private long ppgCount;
    private long imuCount;
    private long lastPpgElapsedNs;
    private long lastImuElapsedNs;

    public static Intent command(Context context, String action) {
        return new Intent(context, WatchRecordingService.class).setAction(action);
    }

    @Override
    public void onCreate() {
        super.onCreate();
        phoneClient = new PhoneMessageClient(this);
        sensorManager = getSystemService(SensorManager.class);
        accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        createNotificationChannel();
        executor.scheduleAtFixedRate(this::flushBuffers, 1L, 1L, TimeUnit.SECONDS);
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? null : intent.getAction();
        if (ACTION_START.equals(action)) {
            startRecording();
        } else if (ACTION_STOP.equals(action)) {
            stopRecording();
        } else if (ACTION_STATUS.equals(action)) {
            sendStatus("Watch service status");
        }
        return START_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onDestroy() {
        stopRecording();
        executor.shutdownNow();
        phoneClient.shutdown();
        super.onDestroy();
    }

    private void startRecording() {
        if (recording) {
            return;
        }
        if (checkSelfPermission(Manifest.permission.BODY_SENSORS) != PackageManager.PERMISSION_GRANTED) {
            sendError("Watch BODY_SENSORS permission denied");
            return;
        }
        recording = true;
        ppgCount = 0L;
        imuCount = 0L;
        lastPpgElapsedNs = 0L;
        lastImuElapsedNs = 0L;
        startElapsedNs = SystemClock.elapsedRealtimeNanos();
        startWallMs = System.currentTimeMillis();
        startForeground(NOTIFICATION_ID, notification("Recording green PPG and accelerometer"));
        acquireWakeLock();
        startAccelerometer();
        startSamsungGreenPpg();
        phoneClient.sendStatus(WearProtocol.WATCH_STARTED, "Watch recording started", true, ppgCount, imuCount);
    }

    private void stopRecording() {
        if (!recording) {
            return;
        }
        recording = false;
        flushBuffers();
        stopSamsungPpg();
        sensorManager.unregisterListener(this);
        releaseWakeLock();
        phoneClient.sendStatus(WearProtocol.WATCH_DONE, "Watch recording stopped", false, ppgCount, imuCount);
        stopForeground(STOP_FOREGROUND_REMOVE);
        stopSelf();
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
                        if (!supported.contains(HealthTrackerType.PPG_CONTINUOUS)) {
                            sendError("Green PPG unavailable: PPG_CONTINUOUS is not supported on this watch");
                            return;
                        }
                        ppgTracker = healthService.getHealthTracker(
                                HealthTrackerType.PPG_CONTINUOUS,
                                Collections.singleton(PpgType.GREEN));
                        ppgTracker.setEventListener(ppgListener);
                    } catch (Exception e) {
                        sendError("Green PPG unavailable: " + clean(e));
                    }
                }

                @Override
                public void onConnectionEnded() {
                    if (recording) {
                        sendError("Samsung Health Sensor SDK connection ended");
                    }
                }

                @Override
                public void onConnectionFailed(HealthTrackerException e) {
                    sendError("Samsung Health Sensor SDK connection failed: " + clean(e));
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
            for (DataPoint point : dataPoints) {
                if (!recording) {
                    return;
                }
                Integer green = readGreen(point);
                if (green == null) {
                    sendError("Green PPG unavailable in Samsung data point");
                    continue;
                }
                long elapsedNs = ppgElapsedNs(point);
                appendPpg(elapsedNs, green);
            }
        }

        @Override
        public void onFlushCompleted() {
            flushBuffers();
        }

        @Override
        public void onError(HealthTracker.TrackerError error) {
            sendError("Green PPG tracker error: " + error.name());
        }
    };

    private Integer readGreen(DataPoint point) {
        try {
            return point.getValue(ValueKey.PpgSet.PPG_GREEN);
        } catch (Exception e) {
            return null;
        }
    }

    private long ppgElapsedNs(DataPoint point) {
        long candidate;
        try {
            candidate = (point.getTimestamp() - startWallMs) * 1_000_000L;
        } catch (Exception e) {
            candidate = SystemClock.elapsedRealtimeNanos() - startElapsedNs;
        }
        if (candidate <= lastPpgElapsedNs) {
            candidate = lastPpgElapsedNs + 1L;
        }
        lastPpgElapsedNs = candidate;
        return candidate;
    }

    private void appendPpg(long elapsedNs, int green) {
        synchronized (bufferLock) {
            ppgRows.append(elapsedNs).append(',').append(green).append('\n');
            ppgCount++;
            if (ppgCount % 25L == 0L) {
                flushBuffers();
            }
        }
    }

    @Override
    public void onSensorChanged(SensorEvent event) {
        if (!recording || event.values.length < 3) {
            return;
        }
        long elapsedNs = event.timestamp - startElapsedNs;
        if (elapsedNs <= lastImuElapsedNs) {
            elapsedNs = lastImuElapsedNs + 1L;
        }
        lastImuElapsedNs = elapsedNs;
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
        if (!ppg.isEmpty()) {
            phoneClient.send(WearProtocol.WATCH_PPG_BATCH, ppg);
        }
        if (!imu.isEmpty()) {
            phoneClient.send(WearProtocol.WATCH_IMU_BATCH, imu);
        }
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
        phoneClient.sendStatus(WearProtocol.WATCH_STATUS, message, recording, ppgCount, imuCount);
    }

    private void sendError(String message) {
        Log.e(TAG, message);
        phoneClient.send(WearProtocol.WATCH_ERROR, message);
    }

    private void acquireWakeLock() {
        try {
            PowerManager powerManager = getSystemService(PowerManager.class);
            wakeLock = powerManager.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "ResearchLogger:Recording");
            wakeLock.acquire(12 * 60 * 60 * 1000L);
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
