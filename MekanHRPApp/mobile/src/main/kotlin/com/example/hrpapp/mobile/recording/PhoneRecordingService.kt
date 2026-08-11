package com.example.hrpapp.mobile.recording

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.os.IBinder
import android.os.PowerManager
import android.os.StatFs
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import androidx.core.app.NotificationCompat
import com.example.hrpapp.mobile.MainActivity
import com.example.hrpapp.shared.PolarTimestampExpander
import com.example.hrpapp.shared.SessionProtocol
import com.example.hrpapp.shared.StartCommand
import com.example.hrpapp.shared.encode
import com.example.hrpapp.shared.effectiveRateHz
import com.google.android.gms.wearable.Wearable
import com.google.android.gms.wearable.PutDataMapRequest
import com.polar.androidcommunications.api.ble.model.DisInfo
import com.polar.sdk.api.PolarBleApi
import com.polar.sdk.api.PolarBleApiCallback
import com.polar.sdk.api.PolarBleApiDefaultImpl
import com.polar.sdk.api.model.EcgSample
import com.polar.sdk.api.model.PolarDeviceInfo
import com.polar.sdk.api.model.PolarHealthThermometerData
import io.reactivex.rxjava3.disposables.Disposable
import java.util.concurrent.atomic.AtomicBoolean

class PhoneRecordingService : Service() {
    private lateinit var store: SessionStore
    private lateinit var wakeLock: PowerManager.WakeLock
    private var api: PolarBleApi? = null
    private var ecgDisposable: Disposable? = null
    private var connectionDisposable: Disposable? = null
    private val handler = Handler(Looper.getMainLooper())
    private var sessionId: String? = null
    private var stoppingSessionId: String? = null
    private var startNs = 0L
    private var polarId = ""
    private var sensorToUnixOffsetNs: Long? = null
    private var firstEcgTimestampNs = Long.MIN_VALUE
    private var lastEcgTimestampNs = Long.MIN_VALUE
    private var ecgCount = 0L
    private var eventCount = 0L
    private val streamStarting = AtomicBoolean(false)
    private val warnings = linkedSetOf<String>()
    @Volatile private var polarConnected = false
    @Volatile private var ecgStreaming = false
    @Volatile private var lastEcgBatchElapsedMs = 0L
    private var lastEcgRecoveryElapsedMs = 0L
    @Volatile private var phoneStopFinalized = false
    @Volatile private var watchStopConfirmed = false

    private val polarTimeout = object : Runnable {
        override fun run() {
            if (sessionId == null || ecgStreaming) return
            synchronized(warnings) { warnings += "Polar H10 connection/ECG stream timed out; auto-connect retried" }
            setPolarState("timeout; auto-connecting nearby H10")
            if (polarConnected) restartEcgStream("ECG start timeout") else autoConnectPolar()
            handler.postDelayed(this, POLAR_CONNECTION_TIMEOUT_MS)
        }
    }
    private val ecgWatchdog = object : Runnable {
        override fun run() {
            if (sessionId == null) return
            val now = SystemClock.elapsedRealtime()
            if (
                ecgStreaming &&
                lastEcgBatchElapsedMs > 0L &&
                now - lastEcgBatchElapsedMs >= ECG_STALE_TIMEOUT_MS &&
                now - lastEcgRecoveryElapsedMs >= ECG_STALE_TIMEOUT_MS
            ) {
                lastEcgRecoveryElapsedMs = now
                synchronized(warnings) {
                    warnings += "Polar ECG samples stopped arriving; stream restart attempted"
                }
                restartEcgStream("ECG data stale")
            }
            handler.postDelayed(this, ECG_WATCHDOG_INTERVAL_MS)
        }
    }
    private val watchStopTimeout = Runnable {
        val id = stoppingSessionId ?: return@Runnable
        store.addWarning(id, "Watch Stop acknowledgement timed out")
        store.writeMetadata(id)
        completeStop(watchConfirmed = false)
    }

    override fun onCreate() {
        super.onCreate()
        store = SessionStore(this)
        wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "HRPApp:phone-recording")
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "Research recording", NotificationManager.IMPORTANCE_LOW),
        )
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> startRecording(
                intent.getStringExtra(EXTRA_POLAR_ID).orEmpty().trim(),
                intent.getStringExtra(EXTRA_SESSION_ID).orEmpty(),
                intent.getLongExtra(EXTRA_START_NS, 0L),
            )
            ACTION_STOP -> when {
                sessionId != null -> stopRecording()
                stoppingSessionId != null -> Unit
                else -> stopSelf(startId)
            }
            ACTION_WATCH_STOPPED -> {
                val stoppedId = intent.getStringExtra(EXTRA_SESSION_ID)
                if (stoppedId != null && stoppedId == stoppingSessionId) {
                    watchStopConfirmed = true
                    if (phoneStopFinalized) completeStop(watchConfirmed = true)
                } else if (sessionId == null && stoppingSessionId == null) {
                    stopSelf(startId)
                }
            }
            ACTION_EVENT -> if (sessionId == null) {
                if (stoppingSessionId == null) stopSelf(startId)
            } else {
                val label = intent.getStringExtra(EXTRA_LABEL).orEmpty().trim()
                val saved = label.isNotBlank() && store.event("marker", label)
                if (saved) {
                    eventCount++
                    uiPrefs().edit()
                        .putString("last_event", label)
                        .putLong("last_event_ns", System.currentTimeMillis() * 1_000_000L)
                        .putLong("event_count", eventCount)
                        .putString("event_state", "saved")
                        .apply()
                } else {
                    synchronized(warnings) { warnings += "Event marker could not be saved: $label" }
                    uiPrefs().edit().putString("event_state", "save failed").apply()
                }
            }
        }
        return if (sessionId == null && stoppingSessionId == null) {
            START_NOT_STICKY
        } else {
            START_REDELIVER_INTENT
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        if (sessionId != null) {
            synchronized(warnings) { warnings += "Phone recording service destroyed unexpectedly" }
            stopRecording(waitForWatch = false)
        }
        handler.removeCallbacks(polarTimeout)
        handler.removeCallbacks(ecgWatchdog)
        handler.removeCallbacks(watchStopTimeout)
        if (wakeLock.isHeld) wakeLock.release()
        super.onDestroy()
    }

    private fun startRecording(deviceId: String, id: String, requestedStartNs: Long) {
        if (sessionId != null || stoppingSessionId != null || id.isBlank()) return
        val available = StatFs(filesDir.absolutePath).availableBytes
        if (available < CRITICAL_STORAGE_BYTES) {
            uiPrefs().edit().putString("recording_state", "error: critical storage unavailable").apply()
            stopSelf()
            return
        }
        polarId = deviceId
        sessionId = id
        startNs = requestedStartNs
        ecgCount = 0
        eventCount = 0
        firstEcgTimestampNs = Long.MIN_VALUE
        lastEcgTimestampNs = Long.MIN_VALUE
        sensorToUnixOffsetNs = null
        streamStarting.set(false)
        warnings.clear()
        polarConnected = false
        ecgStreaming = false
        lastEcgBatchElapsedMs = 0L
        lastEcgRecoveryElapsedMs = 0L
        phoneStopFinalized = false
        watchStopConfirmed = false
        store.start(id, startNs, polarId)
        uiPrefs().edit()
            .putBoolean("recording", true)
            .putBoolean("stopping", false)
            .putString("recording_state", "starting")
            .putString(
                "polar_state",
                if (polarId.isBlank()) "auto-connecting nearby H10" else "connecting to $polarId",
            )
            .putLong("start_ns", startNs)
            .putLong("ppg_count", 0)
            .putLong("imu_count", 0)
            .putLong("ecg_count", 0)
            .putFloat("ppg_rate_hz", 0f)
            .putFloat("imu_rate_hz", 0f)
            .putFloat("ecg_rate_hz", 0f)
            .putLong("watch_status_received_ms", 0)
            .putString("watch_state", "start requested")
            .putBoolean("polar_ble_connected", false)
            .putBoolean("polar_ecg_verified", false)
            .remove("last_ecg_sample_ms")
            .putLong("event_count", 0)
            .remove("last_event")
            .remove("last_event_ns")
            .putString("event_state", "ready")
            .apply()
        wakeLock.acquire()
        startForeground(NOTIFICATION_ID, notification("Starting $id"))
        sendWatch(SessionProtocol.START_PATH, StartCommand(id, startNs).encode())
        sendReliableWatchControl("start", id, startNs)
        connectPolar()
        handler.removeCallbacks(ecgWatchdog)
        handler.postDelayed(ecgWatchdog, ECG_WATCHDOG_INTERVAL_MS)
    }

    private fun connectPolar() {
        val polarApi = PolarBleApiDefaultImpl.defaultImplementation(
            applicationContext,
            setOf(PolarBleApi.PolarBleSdkFeature.FEATURE_POLAR_ONLINE_STREAMING),
        )
        api = polarApi
        polarApi.setApiCallback(object : PolarBleApiCallback() {
            override fun disInformationReceived(identifier: String, disInfo: DisInfo) = Unit
            override fun htsNotificationReceived(identifier: String, data: PolarHealthThermometerData) = Unit

            override fun deviceConnecting(polarDeviceInfo: PolarDeviceInfo) {
                setPolarVerification(bleConnected = false, ecgVerified = false)
                setPolarState("connecting")
            }

            override fun deviceConnected(polarDeviceInfo: PolarDeviceInfo) {
                if (!polarDeviceInfo.name.contains("H10", ignoreCase = true)) {
                    synchronized(warnings) { warnings += "Connected device is not a Polar H10: ${polarDeviceInfo.name}" }
                    setPolarState("wrong device: ${polarDeviceInfo.name}")
                    runCatching { api?.disconnectFromDevice(polarDeviceInfo.deviceId) }
                    polarId = ""
                    autoConnectPolar()
                    return
                }
                polarConnected = true
                connectionDisposable?.dispose()
                connectionDisposable = null
                polarId = polarDeviceInfo.deviceId
                sessionId?.let { store.updatePolarDeviceId(it, polarDeviceInfo.deviceId) }
                uiPrefs().edit().putString("polar_id", polarDeviceInfo.deviceId).apply()
                setPolarVerification(bleConnected = true, ecgVerified = false)
                setPolarState("BLE connected; waiting for ECG: ${polarDeviceInfo.deviceId}")
            }

            override fun deviceDisconnected(polarDeviceInfo: PolarDeviceInfo) {
                if (sessionId == null) return
                polarConnected = false
                ecgStreaming = false
                lastEcgBatchElapsedMs = 0L
                synchronized(warnings) { warnings += "Polar H10 disconnected; reconnect attempted" }
                setPolarVerification(bleConnected = false, ecgVerified = false)
                setPolarState("disconnected; reconnecting")
                ecgDisposable?.dispose()
                ecgDisposable = null
                streamStarting.set(false)
                sensorToUnixOffsetNs = null
                handler.postDelayed({
                    if (sessionId != null) {
                        if (polarId.isBlank()) autoConnectPolar()
                        else runCatching { api?.connectToDevice(polarId) }.onFailure { autoConnectPolar() }
                    }
                }, 2_000L)
            }

            override fun bleSdkFeatureReady(identifier: String, feature: PolarBleApi.PolarBleSdkFeature) {
                if (feature == PolarBleApi.PolarBleSdkFeature.FEATURE_POLAR_ONLINE_STREAMING) {
                    polarId = identifier
                    sessionId?.let { store.updatePolarDeviceId(it, identifier) }
                    startEcgStream()
                }
            }
        })
        handler.removeCallbacks(polarTimeout)
        handler.postDelayed(polarTimeout, POLAR_CONNECTION_TIMEOUT_MS)
        if (polarId.isBlank()) autoConnectPolar() else {
            runCatching { polarApi.connectToDevice(polarId) }.onFailure {
                synchronized(warnings) { warnings += "Polar ID connection failed: ${it.message}; auto-connect used" }
                setPolarState("ID failed; auto-connecting nearby H10")
                autoConnectPolar()
            }
        }
    }

    private fun autoConnectPolar() {
        val polarApi = api ?: return
        if (sessionId == null) return
        connectionDisposable?.dispose()
        connectionDisposable = polarApi.autoConnectToDevice(
            AUTO_CONNECT_RSSI_LIMIT,
            null,
            "H10",
        ).subscribe(
            { setPolarState("nearby H10 found; connecting") },
            { error ->
                synchronized(warnings) { warnings += "Polar auto-connect failed: ${error.message}" }
                setPolarState("auto-connect error: ${error.message}")
            },
        )
    }

    private fun startEcgStream() {
        val polarApi = api ?: return
        if (sessionId == null || ecgDisposable?.isDisposed == false || !streamStarting.compareAndSet(false, true)) return
        ecgDisposable = polarApi.requestStreamSettings(polarId, PolarBleApi.PolarDeviceDataType.ECG)
            .toFlowable()
            .flatMap { settings -> polarApi.startEcgStreaming(polarId, settings.maxSettings()) }
            .subscribe(
                { batch ->
                    streamStarting.set(false)
                    val samples = batch.samples.mapNotNull { it as? EcgSample }
                    if (samples.isEmpty()) return@subscribe
                    if (!ecgStreaming) setPolarState("ECG streaming: $polarId")
                    ecgStreaming = true
                    lastEcgBatchElapsedMs = SystemClock.elapsedRealtime()
                    setPolarVerification(bleConnected = true, ecgVerified = true)
                    uiPrefs().edit().putLong("last_ecg_sample_ms", System.currentTimeMillis()).apply()
                    handler.removeCallbacks(polarTimeout)
                    // The PMD frame anchor represents its final sample; expand backward at exactly 130 Hz.
                    val sensorTimestamps = PolarTimestampExpander.expandLastAnchored(
                        samples.last().timeStamp,
                        samples.size,
                    )
                    var offset = sensorToUnixOffsetNs
                    if (offset == null) {
                        offset = System.currentTimeMillis() * 1_000_000L - sensorTimestamps.last()
                        val projectedFirst = sensorTimestamps.first() + offset
                        if (lastEcgTimestampNs != Long.MIN_VALUE && projectedFirst <= lastEcgTimestampNs) {
                            offset += lastEcgTimestampNs + PolarTimestampExpander.SAMPLE_INTERVAL_NS - projectedFirst
                            synchronized(warnings) { warnings += "Polar timestamp epoch changed after reconnect and was realigned" }
                        }
                        sensorToUnixOffsetNs = offset
                    }
                    samples.indices.forEach { index ->
                        val timestamp = sensorTimestamps[index] + offset
                        if (lastEcgTimestampNs != Long.MIN_VALUE && timestamp <= lastEcgTimestampNs) {
                            synchronized(warnings) { warnings += "Non-monotonic Polar ECG timestamp adjusted" }
                        }
                        val safeTimestamp = maxOf(timestamp, lastEcgTimestampNs + 1L)
                        try {
                            store.appendEcg(safeTimestamp, samples[index].voltage)
                        } catch (error: Throwable) {
                            synchronized(warnings) { warnings += "ECG storage failure: ${error.message}" }
                            stopRecording()
                            return@subscribe
                        }
                        if (firstEcgTimestampNs == Long.MIN_VALUE) {
                            firstEcgTimestampNs = safeTimestamp
                        }
                        lastEcgTimestampNs = safeTimestamp
                        ecgCount++
                    }
                    uiPrefs().edit()
                        .putLong("ecg_count", ecgCount)
                        .putFloat(
                            "ecg_rate_hz",
                            effectiveRateHz(
                                ecgCount,
                                firstEcgTimestampNs,
                                lastEcgTimestampNs,
                            ).toFloat(),
                        )
                        .putString("recording_state", "recording")
                        .apply()
                    updateNotification()
                },
                { error ->
                    streamStarting.set(false)
                    synchronized(warnings) { warnings += "Polar ECG stream error: ${error.message}" }
                    setPolarState("ECG error; reconnecting")
                    ecgStreaming = false
                    setPolarVerification(bleConnected = polarConnected, ecgVerified = false)
                    ecgDisposable = null
                    handler.postDelayed({
                        if (sessionId != null) restartEcgStream("ECG stream error")
                    }, 2_000L)
                },
                {
                    streamStarting.set(false)
                    ecgStreaming = false
                    setPolarVerification(bleConnected = polarConnected, ecgVerified = false)
                    if (sessionId != null) {
                        synchronized(warnings) {
                            warnings += "Polar ECG stream completed unexpectedly; restart attempted"
                        }
                        handler.postDelayed({
                            if (sessionId != null) restartEcgStream("ECG stream ended")
                        }, 2_000L)
                    }
                },
            )
    }

    private fun restartEcgStream(reason: String) {
        if (sessionId == null || !polarConnected) return
        ecgDisposable?.dispose()
        ecgDisposable = null
        streamStarting.set(false)
        ecgStreaming = false
        setPolarVerification(bleConnected = true, ecgVerified = false)
        setPolarState("$reason; restarting ECG")
        handler.removeCallbacks(polarTimeout)
        handler.postDelayed(polarTimeout, POLAR_CONNECTION_TIMEOUT_MS)
        startEcgStream()
    }

    private fun stopRecording(waitForWatch: Boolean = true) {
        val id = sessionId ?: return
        if (stoppingSessionId != null) return
        stoppingSessionId = id
        phoneStopFinalized = false
        watchStopConfirmed = false
        sendWatch(SessionProtocol.STOP_PATH, id.toByteArray(), id)
        sendReliableWatchControl("stop", id, startNs)
        sessionId = null
        ecgDisposable?.dispose()
        ecgDisposable = null
        connectionDisposable?.dispose()
        connectionDisposable = null
        handler.removeCallbacks(polarTimeout)
        handler.removeCallbacks(ecgWatchdog)
        streamStarting.set(false)
        polarConnected = false
        ecgStreaming = false
        setPolarVerification(bleConnected = false, ecgVerified = false)
        api?.shutDown()
        api = null
        val warningSnapshot = synchronized(warnings) { warnings.toList() }
        uiPrefs().edit()
            .putBoolean("recording", false)
            .putBoolean("stopping", waitForWatch)
            .putString("recording_state", "closing phone files and stopping watch PPG")
            .putString("polar_state", "disconnected")
            .putString("watch_state", if (waitForWatch) "stop requested" else "stop unconfirmed")
            .putLong("stop_ns", System.currentTimeMillis() * 1_000_000L)
            .apply()
        if (wakeLock.isHeld) wakeLock.release()
        updateNotification("Closing files and stopping watch PPG")
        if (waitForWatch) {
            Thread {
                runCatching { store.stop(warningSnapshot) }.onFailure { error ->
                    store.addWarning(id, "Phone file finalization failed: ${error.message}")
                    store.writeMetadata(id)
                }
                mainExecutor.execute {
                    phoneStopFinalized = true
                    if (watchStopConfirmed) {
                        completeStop(watchConfirmed = true)
                    } else {
                        uiPrefs().edit()
                            .putString("recording_state", "waiting for watch Stop acknowledgement")
                            .apply()
                        updateNotification("Waiting for watch Stop acknowledgement")
                        handler.removeCallbacks(watchStopTimeout)
                        handler.postDelayed(watchStopTimeout, WATCH_STOP_ACK_TIMEOUT_MS)
                    }
                }
            }.start()
        } else {
            runCatching { store.stop(warningSnapshot) }.onFailure { error ->
                store.addWarning(id, "Phone file finalization failed: ${error.message}")
                store.writeMetadata(id)
            }
            phoneStopFinalized = true
            completeStop(watchConfirmed = false)
        }
    }

    private fun completeStop(watchConfirmed: Boolean) {
        if (stoppingSessionId == null || !phoneStopFinalized) return
        handler.removeCallbacks(watchStopTimeout)
        stoppingSessionId = null
        uiPrefs().edit()
            .putBoolean("recording", false)
            .putBoolean("stopping", false)
            .putString("recording_state", "stopped")
            .putString("watch_state", if (watchConfirmed) "stopped" else "stop acknowledgement timed out")
            .apply()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun sendWatch(
        path: String,
        bytes: ByteArray,
        warningSessionId: String? = sessionId,
    ) {
        Wearable.getNodeClient(this).connectedNodes.addOnSuccessListener { nodes ->
            uiPrefs().edit().putString(
                "watch_state",
                if (nodes.isEmpty()) "disconnected" else "connected",
            ).apply()
            if (nodes.isEmpty()) {
                warningSessionId?.let {
                    store.addWarning(it, "No connected watch when sending $path")
                    store.writeMetadata(it)
                }
            }
            nodes.forEach { node -> Wearable.getMessageClient(this).sendMessage(node.id, path, bytes) }
        }
    }

    private fun sendReliableWatchControl(action: String, id: String, sessionStartNs: Long) {
        val request = PutDataMapRequest.create(SessionProtocol.CONTROL_PATH).apply {
            dataMap.putString("action", action)
            dataMap.putString("session_id", id)
            dataMap.putLong("start_ns", sessionStartNs)
            dataMap.putLong("nonce", System.currentTimeMillis())
        }.asPutDataRequest().setUrgent()
        Wearable.getDataClient(this).putDataItem(request).addOnFailureListener { error ->
            store.addWarning(id, "Failed to queue watch $action command: ${error.message}")
            store.writeMetadata(id)
        }
    }

    private fun setPolarState(value: String) {
        uiPrefs().edit().putString("polar_state", value).apply()
    }

    private fun setPolarVerification(bleConnected: Boolean, ecgVerified: Boolean) {
        uiPrefs().edit()
            .putBoolean("polar_ble_connected", bleConnected)
            .putBoolean("polar_ecg_verified", ecgVerified)
            .apply()
    }

    private fun updateNotification(text: String = "ECG $ecgCount samples") {
        getSystemService(NotificationManager::class.java).notify(
            NOTIFICATION_ID,
            notification(text),
        )
    }

    private fun notification(text: String) = NotificationCompat.Builder(this, CHANNEL_ID)
        .setSmallIcon(android.R.drawable.ic_media_play)
        .setContentTitle("HRP research recording")
        .setContentText(text)
        .setOngoing(true)
        .setContentIntent(
            PendingIntent.getActivity(
                this,
                0,
                Intent(this, MainActivity::class.java),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
            ),
        )
        .build()

    private fun uiPrefs() = getSharedPreferences("hrp_ui", MODE_PRIVATE)

    companion object {
        const val ACTION_START = "com.example.hrpapp.mobile.START"
        const val ACTION_STOP = "com.example.hrpapp.mobile.STOP"
        const val ACTION_EVENT = "com.example.hrpapp.mobile.EVENT"
        const val ACTION_WATCH_STOPPED = "com.example.hrpapp.mobile.WATCH_STOPPED"
        const val EXTRA_SESSION_ID = "session_id"
        const val EXTRA_START_NS = "start_ns"
        const val EXTRA_POLAR_ID = "polar_id"
        const val EXTRA_LABEL = "label"
        private const val CHANNEL_ID = "hrp_phone_recording"
        private const val NOTIFICATION_ID = 101
        private const val CRITICAL_STORAGE_BYTES = 20L * 1024 * 1024
        private const val POLAR_CONNECTION_TIMEOUT_MS = 15_000L
        private const val ECG_WATCHDOG_INTERVAL_MS = 5_000L
        private const val ECG_STALE_TIMEOUT_MS = 8_000L
        private const val WATCH_STOP_ACK_TIMEOUT_MS = 20_000L
        private const val AUTO_CONNECT_RSSI_LIMIT = -65
    }
}
