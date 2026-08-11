package com.example.hrpapp.recording

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.StatFs
import android.os.SystemClock
import com.example.hrpapp.shared.effectiveRateHz
import com.samsung.android.service.health.tracking.ConnectionListener
import com.samsung.android.service.health.tracking.HealthTracker
import com.samsung.android.service.health.tracking.HealthTrackerException
import com.samsung.android.service.health.tracking.HealthTrackingService
import com.samsung.android.service.health.tracking.data.DataPoint
import com.samsung.android.service.health.tracking.data.HealthTrackerType
import com.samsung.android.service.health.tracking.data.PpgType
import com.samsung.android.service.health.tracking.data.ValueKey
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class WatchSensorRecorder(
    context: Context,
    private val sessionId: String,
    private val startNs: Long,
    private val onStatus: (String, Long, Long, Double, Double, String?) -> Unit,
    private val onFatal: (String) -> Unit,
) {
    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())
    private val files = WatchSessionFiles(appContext, sessionId, startNs)
    private val wakeLock = appContext.getSystemService(PowerManager::class.java)
        .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "HRPApp:watch-recording")
    private var healthService: HealthTrackingService? = null
    private var ppgTracker: HealthTracker? = null
    private var imuTracker: HealthTracker? = null
    private val pendingPpgFlush = AtomicReference<FlushRequest?>(null)
    private val pendingImuFlush = AtomicReference<FlushRequest?>(null)
    @Volatile private var stopping = false
    @Volatile private var running = false
    @Volatile private var ppgCount = 0L
    @Volatile private var imuCount = 0L
    @Volatile private var ppgCallbackInProgress = false
    @Volatile private var imuCallbackInProgress = false
    @Volatile private var lastPpgProgressElapsedMs = 0L
    @Volatile private var lastImuProgressElapsedMs = 0L
    private var lastTrackerRecoveryElapsedMs = 0L
    private var firstPpgNs = Long.MIN_VALUE
    private var lastPpgNs = Long.MIN_VALUE
    private var firstImuNs = Long.MIN_VALUE
    private var lastImuNs = Long.MIN_VALUE
    private var nonZeroPpgCount = 0L
    private var invalidPpgStatusCount = 0L
    @Volatile private var lastSignalWarning: String? = null
    private val warnings = Collections.synchronizedSet(linkedSetOf<String>())

    private val ppgListener = object : HealthTracker.TrackerEventListener {
        override fun onDataReceived(dataPoints: MutableList<DataPoint>) {
            if (!running) return
            ppgCallbackInProgress = true
            try {
                dataPoints.sortedBy { it.timestamp }.forEach { point ->
                    val value = point.getValue(ValueKey.PpgSet.PPG_GREEN) ?: return@forEach
                    val status = point.getValue(ValueKey.PpgSet.GREEN_STATUS)
                    if (status != null && status != 0) {
                        invalidPpgStatusCount++
                        reportSignalWarning(
                            "Green PPG status $status: a higher-priority sensor may be active",
                        )
                    }
                    if (value != 0) {
                        nonZeroPpgCount++
                    } else if (ppgCount >= ZERO_SIGNAL_WARNING_SAMPLES && nonZeroPpgCount == 0L) {
                        reportSignalWarning(
                            "Green PPG signal is all zero; check watch contact and competing sensors",
                        )
                    }
                    val timestamp = SensorClock.toEpochNanos(point.timestamp)
                    if (lastPpgNs != Long.MIN_VALUE && timestamp - lastPpgNs > GAP_WARNING_NS) {
                        warnings += "PPG sampling gap detected"
                    }
                    if (firstPpgNs == Long.MIN_VALUE) firstPpgNs = timestamp
                    lastPpgNs = maxOf(lastPpgNs, timestamp)
                    runCatching { files.appendPpg(timestamp, value) }
                        .onFailure { mainHandler.post { onFatal("PPG 저장 실패: ${it.message}") } }
                        .onSuccess {
                            ppgCount++
                            lastPpgProgressElapsedMs = SystemClock.elapsedRealtime()
                        }
                }
            } finally {
                ppgCallbackInProgress = false
            }
        }

        override fun onFlushCompleted() {
            pendingPpgFlush.getAndSet(null)?.latch?.countDown()
        }

        override fun onError(error: HealthTracker.TrackerError?) {
            warnings += "PPG tracker error: ${error ?: "unknown"}"
            mainHandler.post { reconnectTrackers() }
        }
    }

    private val imuListener = object : HealthTracker.TrackerEventListener {
        override fun onDataReceived(dataPoints: MutableList<DataPoint>) {
            if (!running) return
            imuCallbackInProgress = true
            try {
                dataPoints.sortedBy { it.timestamp }.forEach { point ->
                    val x = point.getValue(ValueKey.AccelerometerSet.ACCELEROMETER_X)
                        ?: return@forEach
                    val y = point.getValue(ValueKey.AccelerometerSet.ACCELEROMETER_Y)
                        ?: return@forEach
                    val z = point.getValue(ValueKey.AccelerometerSet.ACCELEROMETER_Z)
                        ?: return@forEach
                    val timestamp = SensorClock.toEpochNanos(point.timestamp)
                    if (lastImuNs != Long.MIN_VALUE && timestamp - lastImuNs > GAP_WARNING_NS) {
                        warnings += "IMU sampling gap detected"
                    }
                    if (firstImuNs == Long.MIN_VALUE) firstImuNs = timestamp
                    lastImuNs = maxOf(lastImuNs, timestamp)
                    runCatching { files.appendImu(timestamp, x, y, z) }
                        .onFailure { mainHandler.post { onFatal("IMU 저장 실패: ${it.message}") } }
                        .onSuccess {
                            imuCount++
                            lastImuProgressElapsedMs = SystemClock.elapsedRealtime()
                        }
                }
            } finally {
                imuCallbackInProgress = false
            }
        }

        override fun onFlushCompleted() {
            pendingImuFlush.getAndSet(null)?.latch?.countDown()
        }

        override fun onError(error: HealthTracker.TrackerError?) {
            warnings += "IMU tracker error: ${error ?: "unknown"}"
            mainHandler.post { reconnectTrackers() }
        }
    }

    private val connectionListener = object : ConnectionListener {
        override fun onConnectionSuccess() {
            mainHandler.post { startTrackers() }
        }

        override fun onConnectionFailed(error: HealthTrackerException?) {
            if (running) {
                mainHandler.post {
                    onFatal("Samsung sensor service 연결 실패: ${error?.message ?: "unknown"}")
                }
            }
        }

        override fun onConnectionEnded() {
            if (!running) return
            warnings += "Samsung sensor service disconnected; reconnect attempted"
            mainHandler.postDelayed({ reconnectTrackers() }, RECONNECT_DELAY_MS)
        }
    }

    private val periodic = object : Runnable {
        override fun run() {
            if (!running) return
            if (StatFs(files.directory.absolutePath).availableBytes < CRITICAL_STORAGE_BYTES) {
                onFatal("Watch 저장공간이 임계치보다 부족합니다")
                return
            }
            runCatching { files.flush() }.onFailure {
                onFatal("Watch 파일 flush 실패: ${it.message}")
                return
            }
            recoverStalledTrackersIfNeeded()
            requestPeriodicFlush("Green PPG", ppgTracker, pendingPpgFlush)
            requestPeriodicFlush("IMU", imuTracker, pendingImuFlush)
            publishStatus("recording")
            mainHandler.postDelayed(this, STATUS_INTERVAL_MS)
        }
    }

    fun start() {
        if (running) return
        if (
            appContext.checkSelfPermission(Manifest.permission.ACTIVITY_RECOGNITION) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            onFatal("워치 앱에서 신체 활동 권한을 허용해야 25 Hz IMU를 기록할 수 있습니다")
            return
        }
        if (StatFs(files.directory.absolutePath).availableBytes < CRITICAL_STORAGE_BYTES) {
            onFatal("Watch 저장공간이 임계치보다 부족합니다")
            return
        }
        running = true
        stopping = false
        val now = SystemClock.elapsedRealtime()
        lastPpgProgressElapsedMs = now
        lastImuProgressElapsedMs = now
        wakeLock.acquire()
        connectTrackers()
        mainHandler.post(periodic)
        publishStatus("starting")
    }

    fun stop(): FinalizedWatchFiles {
        if (!running && !stopping) return files.closeAndFinalize()
        stopping = true
        mainHandler.removeCallbacks(periodic)
        flushTrackersAtStop()
        running = false
        runCatching { ppgTracker?.unsetEventListener() }
        runCatching { imuTracker?.unsetEventListener() }
        ppgTracker = null
        imuTracker = null
        runCatching { healthService?.disconnectService() }
        healthService = null
        if (wakeLock.isHeld) wakeLock.release()
        if (ppgCount > 0 && nonZeroPpgCount == 0L) {
            warnings += "All recorded green PPG values were zero"
        }
        if (invalidPpgStatusCount > 0) {
            warnings += "Green PPG invalid status samples: $invalidPpgStatusCount"
        }
        val finalized = files.closeAndFinalize()
        val warningSnapshot = synchronized(warnings) { warnings.toList() }
        return finalized.copy(
            warnings = (finalized.warnings + warningSnapshot).distinct(),
            ppgRateHz = ppgRateHz(),
            imuRateHz = imuRateHz(),
        )
    }

    private fun connectTrackers() {
        healthService = HealthTrackingService(connectionListener, appContext).also {
            it.connectService()
        }
    }

    private fun startTrackers() {
        if (!running || stopping) return
        val service = healthService ?: return
        val newPpgTracker = runCatching {
            service.getHealthTracker(HealthTrackerType.PPG_CONTINUOUS, setOf(PpgType.GREEN))
        }.getOrElse {
            onFatal("Green PPG를 사용할 수 없습니다: ${it.message ?: it.javaClass.simpleName}")
            return
        }
        val newImuTracker = runCatching {
            service.getHealthTracker(HealthTrackerType.ACCELEROMETER_CONTINUOUS)
        }.getOrElse {
            onFatal("25 Hz raw IMU를 사용할 수 없습니다: ${it.message ?: it.javaClass.simpleName}")
            return
        }
        ppgTracker = newPpgTracker
        imuTracker = newImuTracker
        val now = SystemClock.elapsedRealtime()
        lastPpgProgressElapsedMs = now
        lastImuProgressElapsedMs = now
        runCatching {
            newPpgTracker.setEventListener(ppgListener)
            newImuTracker.setEventListener(imuListener)
        }.onFailure {
            onFatal("Samsung 25 Hz sensor listener 시작 실패: ${it.message}")
        }.onSuccess {
            publishStatus("recording")
        }
    }

    private fun reconnectTrackers() {
        if (!running || stopping) return
        pendingPpgFlush.getAndSet(null)?.latch?.countDown()
        pendingImuFlush.getAndSet(null)?.latch?.countDown()
        runCatching { ppgTracker?.unsetEventListener() }
        runCatching { imuTracker?.unsetEventListener() }
        ppgTracker = null
        imuTracker = null
        runCatching { healthService?.disconnectService() }
        healthService = null
        mainHandler.postDelayed({ if (running && !stopping) connectTrackers() }, RECONNECT_DELAY_MS)
    }

    private fun requestPeriodicFlush(
        name: String,
        tracker: HealthTracker?,
        pending: AtomicReference<FlushRequest?>,
    ) {
        if (tracker == null || !running || stopping) return
        val now = SystemClock.elapsedRealtime()
        pending.get()?.let { existing ->
            if (now - existing.requestedAtElapsedMs < FLUSH_STALE_MS) return
            if (pending.compareAndSet(existing, null)) {
                existing.latch.countDown()
                warnings += "$name flush completion timed out; flush state was recovered"
            } else {
                return
            }
        }
        val request = FlushRequest(CountDownLatch(1), now)
        if (!pending.compareAndSet(null, request)) return
        val accepted = runCatching { tracker.flush() }.getOrDefault(false)
        if (!accepted) {
            pending.compareAndSet(request, null)
            warnings += "$name periodic flush was rejected"
        }
    }

    private fun recoverStalledTrackersIfNeeded() {
        if (stopping) return
        val now = SystemClock.elapsedRealtime()
        val ppgStalled = ppgTracker != null &&
            now - lastPpgProgressElapsedMs >= NO_PROGRESS_TIMEOUT_MS
        val imuStalled = imuTracker != null &&
            now - lastImuProgressElapsedMs >= NO_PROGRESS_TIMEOUT_MS
        if (!ppgStalled && !imuStalled) return
        if (now - lastTrackerRecoveryElapsedMs < NO_PROGRESS_TIMEOUT_MS) return
        lastTrackerRecoveryElapsedMs = now
        lastPpgProgressElapsedMs = now
        lastImuProgressElapsedMs = now
        val stalledNames = buildList {
            if (ppgStalled) add("Green PPG")
            if (imuStalled) add("IMU")
        }.joinToString(" and ")
        reportSignalWarning("$stalledNames data stalled; Samsung trackers reconnect attempted")
        reconnectTrackers()
    }

    /** Drains both Samsung screen-off batches before listeners and CSV writers are closed. */
    private fun flushTrackersAtStop() {
        clearOutstandingFlush("Green PPG", pendingPpgFlush)
        clearOutstandingFlush("IMU", pendingImuFlush)
        val requests = listOfNotNull(
            scheduleFinalFlush("Green PPG", ppgTracker, pendingPpgFlush),
            scheduleFinalFlush("IMU", imuTracker, pendingImuFlush),
        )
        val deadline = SystemClock.elapsedRealtime() + FLUSH_TIMEOUT_MS
        requests.forEach { named ->
            val remaining = (deadline - SystemClock.elapsedRealtime()).coerceAtLeast(0L)
            val completed = runCatching {
                named.request.latch.await(remaining, TimeUnit.MILLISECONDS)
            }.getOrDefault(false)
            if (!completed) warnings += "${named.name} final flush timed out"
        }
        // Samsung can deliver onDataReceived after onFlushCompleted.
        runCatching { Thread.sleep(POST_FLUSH_GRACE_MS) }
        val callbackDeadline = SystemClock.elapsedRealtime() + CALLBACK_DRAIN_TIMEOUT_MS
        while (
            (ppgCallbackInProgress || imuCallbackInProgress) &&
            SystemClock.elapsedRealtime() < callbackDeadline
        ) {
            runCatching { Thread.sleep(25L) }
        }
        requests.forEach { named ->
            named.pending.compareAndSet(named.request, null)
        }
    }

    private fun clearOutstandingFlush(
        name: String,
        pending: AtomicReference<FlushRequest?>,
    ) {
        val existing = pending.get() ?: return
        val age = SystemClock.elapsedRealtime() - existing.requestedAtElapsedMs
        val remaining = (FLUSH_TIMEOUT_MS - age).coerceAtLeast(0L)
        val completed = runCatching {
            existing.latch.await(remaining, TimeUnit.MILLISECONDS)
        }.getOrDefault(false)
        if (!completed && pending.compareAndSet(existing, null)) {
            existing.latch.countDown()
            warnings += "Outstanding $name flush timed out during Stop"
        }
    }

    private fun scheduleFinalFlush(
        name: String,
        tracker: HealthTracker?,
        pending: AtomicReference<FlushRequest?>,
    ): NamedFlush? {
        if (tracker == null) return null
        val request = FlushRequest(CountDownLatch(1), SystemClock.elapsedRealtime())
        if (!pending.compareAndSet(null, request)) {
            warnings += "$name final flush could not be scheduled"
            return null
        }
        val accepted = runCatching { tracker.flush() }.getOrElse {
            warnings += "$name final flush failed: ${it.message}"
            false
        }
        if (!accepted) {
            pending.compareAndSet(request, null)
            warnings += "$name final flush was rejected"
            return null
        }
        return NamedFlush(name, request, pending)
    }

    private fun publishStatus(state: String) {
        onStatus(state, ppgCount, imuCount, ppgRateHz(), imuRateHz(), lastSignalWarning)
    }

    private fun ppgRateHz() = effectiveRateHz(ppgCount, firstPpgNs, lastPpgNs)
    private fun imuRateHz() = effectiveRateHz(imuCount, firstImuNs, lastImuNs)

    private fun reportSignalWarning(message: String) {
        if (lastSignalWarning == message) return
        lastSignalWarning = message
        warnings += message
        onStatus(
            "recording_warning",
            ppgCount,
            imuCount,
            ppgRateHz(),
            imuRateHz(),
            message,
        )
    }

    private data class FlushRequest(
        val latch: CountDownLatch,
        val requestedAtElapsedMs: Long,
    )

    private data class NamedFlush(
        val name: String,
        val request: FlushRequest,
        val pending: AtomicReference<FlushRequest?>,
    )

    private companion object {
        private const val CRITICAL_STORAGE_BYTES = 20L * 1024 * 1024
        private const val ZERO_SIGNAL_WARNING_SAMPLES = 100L
        private const val GAP_WARNING_NS = 100_000_000L
        private const val STATUS_INTERVAL_MS = 5_000L
        private const val RECONNECT_DELAY_MS = 2_000L
        private const val FLUSH_TIMEOUT_MS = 3_000L
        private const val FLUSH_STALE_MS = 12_000L
        private const val NO_PROGRESS_TIMEOUT_MS = 20_000L
        private const val POST_FLUSH_GRACE_MS = 1_000L
        private const val CALLBACK_DRAIN_TIMEOUT_MS = 3_000L
    }
}
