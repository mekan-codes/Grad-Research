package com.researchlogger.phone.polar;

import android.Manifest;
import android.bluetooth.BluetoothAdapter;
import android.content.Context;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.SystemClock;
import android.util.Log;

import com.polar.sdk.api.PolarBleApi;
import com.polar.sdk.api.PolarBleApiCallback;
import com.polar.sdk.api.PolarBleApiDefaultImpl;
import com.polar.androidcommunications.api.ble.model.DisInfo;
import com.polar.sdk.api.model.PolarDeviceInfo;
import com.polar.sdk.api.model.PolarHealthThermometerData;
import com.polar.sdk.api.model.PolarSensorSetting;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

import io.reactivex.rxjava3.core.Flowable;
import io.reactivex.rxjava3.disposables.Disposable;

public final class PolarH10Recorder {
    public interface Sink {
        void onEcg(long timestampNs, int ecgUv);
        void onStatus(String status);
        void onWarning(String warning);
        long sessionStartNs();
    }

    private static final String TAG = "ResearchLoggerPolar";
    private static final long ECG_INTERVAL_NS = 1_000_000_000L / 130L;

    private final Context context;
    private final PolarBleApi api;
    private volatile String connectedDeviceId;
    private volatile CountDownLatch connectedLatch;
    private volatile CountDownLatch disconnectedLatch;
    private Disposable scanDisposable;
    private volatile Disposable ecgDisposable;
    private final PolarTimestampAligner timestampAligner = new PolarTimestampAligner();
    private final ScheduledExecutorService recovery = Executors.newSingleThreadScheduledExecutor();
    private final AtomicBoolean streamStarting = new AtomicBoolean(false);
    private final AtomicLong readinessGeneration = new AtomicLong();
    private final AtomicLong recordingGeneration = new AtomicLong();
    private volatile boolean ecgSamplesArriving;
    private volatile boolean closed;
    private volatile boolean running;
    private volatile Sink activeSink;
    private volatile Sink connectionSink;

    public PolarH10Recorder(Context context) {
        this.context = context.getApplicationContext();
        api = PolarBleApiDefaultImpl.defaultImplementation(
                this.context,
                EnumSet.of(
                        PolarBleApi.PolarBleSdkFeature.FEATURE_POLAR_ONLINE_STREAMING,
                        PolarBleApi.PolarBleSdkFeature.FEATURE_DEVICE_INFO,
                        PolarBleApi.PolarBleSdkFeature.FEATURE_BATTERY_INFO));
        api.setAutomaticReconnection(true);
        // Debug diagnostics only; keep sensor payloads out of normal status messages.
        if ((this.context.getApplicationInfo().flags
                & android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0) {
            api.setApiLogger(message -> {
                if (!message.contains(" hex:")) Log.d(TAG, message);
            });
        }
        api.setApiCallback(new PolarBleApiCallback() {
            @Override
            public void blePowerStateChanged(boolean powered) {
                if (!powered && connectionSink != null) {
                    connectionSink.onWarning("Bluetooth is off; turn it on to connect the Polar H10");
                }
            }

            @Override
            public void deviceConnecting(PolarDeviceInfo polarDeviceInfo) {
                if (connectionSink != null) {
                    connectionSink.onStatus("Connecting Polar H10 " + polarDeviceInfo.getDeviceId());
                }
            }

            @Override
            public void deviceConnected(PolarDeviceInfo polarDeviceInfo) {
                connectedDeviceId = polarDeviceInfo.getDeviceId();
                if (connectionSink != null) {
                    connectionSink.onStatus("Bluetooth connected; waiting for ECG service");
                    monitorReadiness(connectedDeviceId, connectionSink);
                }
                CountDownLatch latch = connectedLatch;
                if (latch != null) {
                    latch.countDown();
                }
            }

            @Override
            public void deviceDisconnected(PolarDeviceInfo polarDeviceInfo) {
                if (polarDeviceInfo.getDeviceId().equals(connectedDeviceId)) {
                    connectedDeviceId = null;
                    readinessGeneration.incrementAndGet();
                    ecgSamplesArriving = false;
                    if (ecgDisposable != null) ecgDisposable.dispose();
                    ecgDisposable = null;
                    CountDownLatch disconnect = disconnectedLatch;
                    if (disconnect != null) disconnect.countDown();
                    Sink sink = activeSink;
                    if (running && sink != null && disconnect == null) {
                        sink.onWarning("Polar H10 disconnected; automatic reconnection started");
                        scheduleReconnect(polarDeviceInfo.getDeviceId(), sink);
                    } else if (connectionSink != null) {
                        connectionSink.onWarning("Polar H10 disconnected; tap Connect H10 to reconnect");
                    }
                }
            }

            @Override
            public void bleSdkFeatureReady(String identifier, PolarBleApi.PolarBleSdkFeature feature) {
                Log.i(TAG, "Polar feature ready: " + feature);
                Sink sink = connectionSink;
                if (sink != null && identifier.equals(connectedDeviceId)
                        && feature == PolarBleApi.PolarBleSdkFeature.FEATURE_POLAR_ONLINE_STREAMING) {
                    monitorReadiness(identifier, sink);
                }
            }

            @Override
            public void disInformationReceived(String identifier, DisInfo disInfo) {
            }

            @Override
            public void htsNotificationReceived(String identifier, PolarHealthThermometerData data) {
            }
        });
    }

    public String getConnectedDeviceId() {
        return connectedDeviceId;
    }

    public String getConnectionStatus() {
        if (connectedDeviceId == null) return "Not connected";
        if (ecgSamplesArriving && running) return "ECG samples arriving";
        return isEcgReady(connectedDeviceId) ? "ECG service ready"
                : "Bluetooth connected; ECG service not ready";
    }

    public boolean connect(Sink sink) {
        return connect(sink, true);
    }

    private boolean connect(Sink sink, boolean retryUnreadyConnection) {
        connectionSink = sink;
        if (!hasBlePermission()) {
            sink.onWarning("Bluetooth permission denied; allow Nearby devices to connect the Polar H10");
            return false;
        }
        BluetoothAdapter bluetooth = BluetoothAdapter.getDefaultAdapter();
        if (bluetooth == null || !bluetooth.isEnabled()) {
            sink.onWarning("Bluetooth is off; turn it on to connect the Polar H10");
            return false;
        }
        try {
            String deviceId = connectedDeviceId;
            if (deviceId != null) {
                if (!retryUnreadyConnection || isEcgReady(deviceId)) {
                    sink.onStatus(getConnectionStatus());
                    monitorReadiness(deviceId, sink);
                    return true;
                }
                // Retry service discovery on a fresh connection after another app releases H10.
                sink.onStatus("Reconnecting Bluetooth to discover the ECG service");
                disconnectedLatch = new CountDownLatch(1);
                api.disconnectFromDevice(deviceId);
                if (!disconnectedLatch.await(5L, TimeUnit.SECONDS)) {
                    sink.onWarning("H10 disconnect timed out; ECG is unavailable");
                    return false;
                }
                disconnectedLatch = null;
            } else {
                deviceId = findH10(sink);
            }
            if (deviceId == null) {
                sink.onWarning("Polar H10 not found. Wear the moistened belt and keep it near the phone, then retry.");
                return false;
            }

            connectedLatch = new CountDownLatch(1);
            sink.onStatus("Connecting Polar H10 " + deviceId);
            api.connectToDevice(deviceId);
            boolean connected = connectedLatch.await(20, TimeUnit.SECONDS);
            connectedLatch = null;
            if (!connected || !deviceId.equals(connectedDeviceId)) {
                sink.onWarning("Polar H10 connection timed out; check the belt and retry");
                return false;
            }
            sink.onStatus(getConnectionStatus());
            return true;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            sink.onWarning("Polar H10 connection interrupted");
            return false;
        } catch (Exception e) {
            sink.onWarning("Polar H10 connection failed: " + clean(e));
            return false;
        } finally {
            connectedLatch = null;
            disconnectedLatch = null;
        }
    }

    public boolean start(Sink sink) {
        timestampAligner.reset();
        recordingGeneration.incrementAndGet();
        ecgSamplesArriving = false;
        activeSink = sink;
        running = true;
        if (!connect(sink, false)) return false;
        String deviceId = connectedDeviceId;
        monitorReadiness(deviceId, sink);
        return true;
    }

    public void stop() {
        running = false;
        recordingGeneration.incrementAndGet();
        ecgSamplesArriving = false;
        activeSink = null;
        if (ecgDisposable != null) {
            ecgDisposable.dispose();
            ecgDisposable = null;
        }
        if (scanDisposable != null) {
            scanDisposable.dispose();
            scanDisposable = null;
        }
    }

    public void shutdown() {
        closed = true;
        readinessGeneration.incrementAndGet();
        stop();
        recovery.shutdownNow();
        try {
            api.shutDown();
        } catch (Exception ignored) {
        }
    }

    private boolean isEcgReady(String deviceId) {
        return deviceId != null && api.isFeatureReady(deviceId,
                PolarBleApi.PolarBleSdkFeature.FEATURE_POLAR_ONLINE_STREAMING);
    }

    private void monitorReadiness(String deviceId, Sink sink) {
        long generation = readinessGeneration.incrementAndGet();
        long startedMs = SystemClock.elapsedRealtime();
        recovery.execute(() -> checkReadiness(deviceId, sink, generation, startedMs, false));
    }

    private void checkReadiness(String deviceId, Sink sink, long generation,
                                long startedMs, boolean warned) {
        if (closed || generation != readinessGeneration.get()
                || deviceId == null || !deviceId.equals(connectedDeviceId)) return;
        if (isEcgReady(deviceId)) {
            if (running && activeSink != null) {
                startEcgStream(deviceId, activeSink, recordingGeneration.get());
            } else {
                sink.onStatus("ECG service ready");
            }
            return;
        }
        if (!warned && SystemClock.elapsedRealtime() - startedMs >= 20_000L) {
            Log.w(TAG, "Bluetooth connected but Polar online streaming service is unavailable");
            sink.onWarning("ECG unavailable: Bluetooth connected, ECG service not ready. "
                    + "Disconnect H10 in Polar Flow/Beat or other collectors, then tap Connect H10.");
            warned = true;
        }
        final boolean warningSent = warned;
        recovery.schedule(() -> checkReadiness(deviceId, sink, generation, startedMs, warningSent),
                2L, TimeUnit.SECONDS);
    }

    private boolean currentRecording(String deviceId, Sink sink, long generation) {
        return !closed && running && activeSink == sink
                && generation == recordingGeneration.get() && deviceId.equals(connectedDeviceId);
    }

    private boolean startEcgStream(String deviceId, Sink sink, long generation) {
        if (deviceId == null || !currentRecording(deviceId, sink, generation)
                || !streamStarting.compareAndSet(false, true)) return false;
        try {
            if (ecgDisposable != null && !ecgDisposable.isDisposed()) return true;
            if (!isEcgReady(deviceId)) {
                monitorReadiness(deviceId, sink);
                return false;
            }
            sink.onStatus("ECG service ready; waiting for first ECG samples");
            PolarSensorSetting settings = api
                    .requestStreamSettings(deviceId, PolarBleApi.PolarDeviceDataType.ECG)
                    .timeout(10L, TimeUnit.SECONDS)
                    .blockingGet()
                    .maxSettings();
            if (!currentRecording(deviceId, sink, generation)) return false;
            Flowable<?> flowable = api.startEcgStreaming(deviceId, settings)
                    .timeout(10L, TimeUnit.SECONDS);
            ecgDisposable = flowable.subscribe(
                    data -> {
                        if (currentRecording(deviceId, sink, generation)) handleEcgBatch(data, sink);
                    },
                    error -> {
                        if (!currentRecording(deviceId, sink, generation)) return;
                        ecgSamplesArriving = false;
                        ecgDisposable = null;
                        Log.w(TAG, "Polar ECG stream failed", error);
                        sink.onWarning("Polar ECG stream error; restart scheduled: " + clean(error));
                        scheduleStreamRestart(deviceId, sink, generation);
                    });
            return true;
        } catch (Exception e) {
            if (!currentRecording(deviceId, sink, generation)) return false;
            Log.w(TAG, "Polar ECG start failed", e);
            sink.onWarning("Polar ECG restart failed: " + clean(e));
            scheduleStreamRestart(deviceId, sink, generation);
            return false;
        } finally {
            streamStarting.set(false);
        }
    }

    private void scheduleStreamRestart(String deviceId, Sink sink, long generation) {
        if (deviceId == null || !currentRecording(deviceId, sink, generation)) return;
        recovery.schedule(() -> startEcgStream(deviceId, sink, generation), 2L, TimeUnit.SECONDS);
    }

    private void scheduleReconnect(String deviceId, Sink sink) {
        if (!running || deviceId == null) return;
        long generation = recordingGeneration.get();
        recovery.schedule(() -> {
            if (!running || closed || generation != recordingGeneration.get()) return;
            try {
                api.connectToDevice(deviceId);
            } catch (Exception e) {
                sink.onWarning("Polar reconnect failed; retrying: " + clean(e));
                scheduleReconnect(deviceId, sink);
            }
        }, 2L, TimeUnit.SECONDS);
    }

    private String findH10(Sink sink) throws InterruptedException {
        CountDownLatch latch = new CountDownLatch(1);
        final String[] found = new String[1];
        sink.onStatus("Searching for Polar H10");
        scanDisposable = api.searchForDevice()
                .timeout(15, TimeUnit.SECONDS)
                .subscribe(device -> {
                    if (isH10(device)) {
                        found[0] = device.getDeviceId();
                        latch.countDown();
                    }
                }, error -> {
                    Log.w(TAG, "Polar H10 scan failed", error);
                    sink.onWarning("Polar H10 scan failed: " + clean(error));
                    latch.countDown();
                });
        latch.await(16, TimeUnit.SECONDS);
        if (scanDisposable != null) {
            scanDisposable.dispose();
            scanDisposable = null;
        }
        return found[0];
    }

    private boolean isH10(PolarDeviceInfo device) {
        String name = device.getName() == null ? "" : device.getName().toLowerCase(Locale.US);
        return device.isConnectable() && name.contains("h10");
    }

    private void handleEcgBatch(Object batch, Sink sink) {
        Object samplesObject = call(batch, "getSamples");
        if (!(samplesObject instanceof Iterable<?>)) {
            sink.onWarning("Polar ECG batch had no readable samples");
            return;
        }

        List<Object> samples = new ArrayList<>();
        for (Object sample : (Iterable<?>) samplesObject) samples.add(sample);
        if (samples.isEmpty()) return;

        if (!ecgSamplesArriving) {
            ecgSamplesArriving = true;
            Log.i(TAG, "First ECG batch received: " + samples.size() + " samples");
            sink.onStatus("ECG samples arriving");
        }

        long batchTimestamp = longOrZero(call(batch, "getTimeStamp"));
        long[] rawTimestamps = new long[samples.size()];
        for (int index = 0; index < samples.size(); index++) {
            long sampleTimestamp = longOrZero(call(samples.get(index), "getTimeStamp"));
            if (sampleTimestamp > 0L) {
                rawTimestamps[index] = sampleTimestamp;
            } else if (batchTimestamp > 0L) {
                // Polar PMD exposes the batch timestamp as the final-sample anchor.
                rawTimestamps[index] = batchTimestamp - ((samples.size() - 1L - index) * ECG_INTERVAL_NS);
            }
        }
        long rawLast = rawTimestamps[rawTimestamps.length - 1];
        long receivedNs = System.currentTimeMillis() * 1_000_000L;
        if (timestampAligner.anchor(rawLast, receivedNs)
                && timestampAligner.usesPhoneReceiptAnchor()) {
            sink.onWarning("Polar sensor clock aligned to phone receipt time; Bluetooth delay limits exact ECG alignment");
        }

        for (int index = 0; index < samples.size(); index++) {
            Object sample = samples.get(index);
            int ecgUv = intOrZero(firstNonNull(call(sample, "getVoltage"), call(sample, "getEcg")));
            long timestampNs;
            if (rawTimestamps[index] > 0L && rawLast > 0L) {
                timestampNs = timestampAligner.toPhoneEpochNs(rawTimestamps[index]);
            } else {
                timestampNs = System.currentTimeMillis() * 1_000_000L
                        - ((samples.size() - 1L - index) * ECG_INTERVAL_NS);
                sink.onWarning("Polar ECG timestamp missing; generated from phone receipt time");
            }
            sink.onEcg(timestampNs, ecgUv);
        }
    }

    private boolean hasBlePermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            return context.checkSelfPermission(Manifest.permission.BLUETOOTH_SCAN) == PackageManager.PERMISSION_GRANTED
                    && context.checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT) == PackageManager.PERMISSION_GRANTED;
        }
        return context.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED;
    }

    private static Object call(Object target, String methodName) {
        if (target == null) {
            return null;
        }
        try {
            Method method = target.getClass().getMethod(methodName);
            return method.invoke(target);
        } catch (Exception ignored) {
            return null;
        }
    }

    private static Object firstNonNull(Object first, Object second) {
        return first != null ? first : second;
    }

    private static long longOrZero(Object value) {
        return value instanceof Number ? ((Number) value).longValue() : 0L;
    }

    private static int intOrZero(Object value) {
        return value instanceof Number ? ((Number) value).intValue() : 0;
    }

    private static String clean(Throwable throwable) {
        String message = throwable.getMessage();
        return message == null ? throwable.getClass().getSimpleName() : message;
    }
}
