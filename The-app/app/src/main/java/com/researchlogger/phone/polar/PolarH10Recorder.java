package com.researchlogger.phone.polar;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.os.Build;
import android.util.Log;

import com.polar.sdk.api.PolarBleApi;
import com.polar.sdk.api.PolarBleApiCallback;
import com.polar.sdk.api.PolarBleApiDefaultImpl;
import com.polar.androidcommunications.api.ble.model.DisInfo;
import com.polar.sdk.api.model.PolarDeviceInfo;
import com.polar.sdk.api.model.PolarHealthThermometerData;
import com.polar.sdk.api.model.PolarSensorSetting;

import java.lang.reflect.Method;
import java.util.EnumSet;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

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
    private Disposable scanDisposable;
    private Disposable ecgDisposable;

    public PolarH10Recorder(Context context) {
        this.context = context.getApplicationContext();
        api = PolarBleApiDefaultImpl.defaultImplementation(
                this.context,
                EnumSet.of(
                        PolarBleApi.PolarBleSdkFeature.FEATURE_POLAR_ONLINE_STREAMING,
                        PolarBleApi.PolarBleSdkFeature.FEATURE_DEVICE_INFO,
                        PolarBleApi.PolarBleSdkFeature.FEATURE_BATTERY_INFO));
        api.setAutomaticReconnection(true);
        api.setApiCallback(new PolarBleApiCallback() {
            @Override
            public void blePowerStateChanged(boolean powered) {
            }

            @Override
            public void deviceConnecting(PolarDeviceInfo polarDeviceInfo) {
            }

            @Override
            public void deviceConnected(PolarDeviceInfo polarDeviceInfo) {
                connectedDeviceId = polarDeviceInfo.getDeviceId();
                CountDownLatch latch = connectedLatch;
                if (latch != null) {
                    latch.countDown();
                }
            }

            @Override
            public void deviceDisconnected(PolarDeviceInfo polarDeviceInfo) {
                if (polarDeviceInfo.getDeviceId().equals(connectedDeviceId)) {
                    connectedDeviceId = null;
                }
            }

            @Override
            public void bleSdkFeatureReady(String identifier, PolarBleApi.PolarBleSdkFeature feature) {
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

    public boolean start(Sink sink) {
        if (!hasBlePermission()) {
            sink.onWarning("Bluetooth permission denied; Polar ECG did not start");
            return false;
        }
        try {
            String deviceId = connectedDeviceId;
            if (deviceId == null) {
                deviceId = findH10(sink);
            }
            if (deviceId == null) {
                sink.onWarning("Polar H10 not found; ECG sample count will remain zero");
                return false;
            }

            connectedLatch = new CountDownLatch(1);
            sink.onStatus("Connecting Polar H10 " + deviceId);
            api.connectToDevice(deviceId);
            connectedLatch.await(20, TimeUnit.SECONDS);
            connectedLatch = null;
            connectedDeviceId = deviceId;

            PolarSensorSetting settings = api
                    .requestStreamSettings(deviceId, PolarBleApi.PolarDeviceDataType.ECG)
                    .blockingGet()
                    .maxSettings();
            Flowable<?> flowable = api.startEcgStreaming(deviceId, settings);
            ecgDisposable = flowable.subscribe(
                    data -> handleEcgBatch(data, sink),
                    error -> sink.onWarning("Polar ECG stream error: " + clean(error)));
            sink.onStatus("Polar H10 ECG recording");
            return true;
        } catch (Exception e) {
            sink.onWarning("Polar ECG start failed: " + clean(e));
            return false;
        }
    }

    public void stop() {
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
        stop();
        try {
            api.shutDown();
        } catch (Exception ignored) {
        }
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
                }, error -> latch.countDown());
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

        long batchTimestamp = longOrZero(call(batch, "getTimeStamp"));
        int count = 0;
        for (Object ignored : (Iterable<?>) samplesObject) {
            count++;
        }
        int index = 0;
        for (Object sample : (Iterable<?>) samplesObject) {
            int ecgUv = intOrZero(firstNonNull(call(sample, "getVoltage"), call(sample, "getEcg")));
            long sampleTimestamp = longOrZero(call(sample, "getTimeStamp"));
            long timestampNs;
            if (sampleTimestamp > 0L) {
                timestampNs = sampleTimestamp;
            } else if (batchTimestamp > 0L) {
                // Polar BLE SDK ECG batches are treated as first-sample anchored when only a batch timestamp is exposed.
                timestampNs = batchTimestamp + (index * ECG_INTERVAL_NS);
            } else {
                timestampNs = sink.sessionStartNs() + (index * ECG_INTERVAL_NS);
                sink.onWarning("Polar ECG timestamp missing; generated from phone session clock");
            }
            sink.onEcg(timestampNs, ecgUv);
            index++;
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
