package com.example.hrpapp.recording

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import androidx.core.app.NotificationCompat
import com.example.hrpapp.presentation.MainActivity
import com.example.hrpapp.shared.StartCommand
import java.util.concurrent.atomic.AtomicBoolean

class WatchRecordingService : Service() {
    private lateinit var sender: WearDataSender
    private val mainHandler = Handler(Looper.getMainLooper())
    private var recorder: WatchSensorRecorder? = null
    private var activeSessionId: String? = null
    private var activeStartNs: Long? = null
    private val finalizing = AtomicBoolean(false)

    override fun onCreate() {
        super.onCreate()
        sender = WearDataSender(this)
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "Research recording", NotificationManager.IMPORTANCE_LOW),
        )
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> startRecording(
                StartCommand(
                    intent.getStringExtra(EXTRA_SESSION_ID) ?: return START_REDELIVER_INTENT,
                    intent.getLongExtra(EXTRA_START_NS, 0L),
                ),
            )
            ACTION_STOP -> {
                val requestedSession = intent.getStringExtra(EXTRA_SESSION_ID)
                when {
                    finalizing.get() -> Unit
                    recorder == null -> stopSelf(startId)
                    requestedSession != null && requestedSession != activeSessionId -> Unit
                    else -> stopRecording("Stopped by phone")
                }
            }
        }
        return if (recorder == null) START_NOT_STICKY else START_REDELIVER_INTENT
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        if (recorder != null) stopRecording("Watch recording service destroyed")
        super.onDestroy()
    }

    private fun startRecording(command: StartCommand) {
        if (finalizing.get()) return
        if (recorder != null) {
            if (activeSessionId == command.sessionId) return
            stopRecording("Replaced by a new session")
        }
        activeSessionId = command.sessionId
        activeStartNs = command.sessionStartEpochNs
        startForeground(NOTIFICATION_ID, notification("Starting sensors"))
        val newRecorder = WatchSensorRecorder(
            context = this,
            sessionId = command.sessionId,
            startNs = command.sessionStartEpochNs,
            onStatus = { state, ppg, imu, ppgRateHz, imuRateHz, warning ->
                val detail = buildString {
                    append(
                        "Green PPG $ppg · ${"%.2f".format(ppgRateHz)} Hz · " +
                            "IMU $imu · ${"%.2f".format(imuRateHz)} Hz",
                    )
                    if (warning != null) append(" · $warning")
                }
                WatchRecordingState.update(detail)
                sender.status(
                    state,
                    detail,
                    activeSessionId,
                    ppg,
                    imu,
                    activeStartNs,
                    warning?.let(::listOf).orEmpty(),
                    ppgRateHz,
                    imuRateHz,
                )
                getSystemService(NotificationManager::class.java)
                    .notify(NOTIFICATION_ID, notification(detail))
            },
            onFatal = { message ->
                sender.status("error", message, activeSessionId, 0, 0, activeStartNs)
                WatchRecordingState.update(message)
                stopRecording(message)
            },
        )
        recorder = newRecorder
        newRecorder.start()
    }

    private fun stopRecording(reason: String) {
        val current = recorder ?: return
        val session = activeSessionId ?: return
        if (!finalizing.compareAndSet(false, true)) return
        recorder = null
        WatchRecordingState.update("마지막 PPG batch 저장 중")
        sender.status(
            "stopping",
            "Draining final Green PPG batch",
            session,
            0,
            0,
            activeStartNs,
        )
        Thread {
            val finalized = runCatching { current.stop() }.getOrElse { error ->
                sender.status("error", "Watch 파일 마감 실패: ${error.message}", session, 0, 0, activeStartNs)
                mainExecutor.execute {
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                }
                return@Thread
            }
            val detail = buildString {
                append("$reason · PPG ${finalized.ppgCount} · IMU ${finalized.imuCount}")
                if (finalized.warnings.isNotEmpty()) append(" · ${finalized.warnings.joinToString("; ")}")
            }
            sender.status(
                "stopped",
                detail,
                session,
                finalized.ppgCount,
                finalized.imuCount,
                activeStartNs,
                finalized.warnings,
                finalized.ppgRateHz,
                finalized.imuRateHz,
            )
            WatchRecordingState.update("전송 중 · PPG ${finalized.ppgCount} · IMU ${finalized.imuCount}")
            val transferFinished = AtomicBoolean(false)
            val finishTransfer: (Boolean) -> Unit = { success ->
                if (transferFinished.compareAndSet(false, true)) {
                    if (!success) {
                        sender.status(
                            "error",
                            "Watch file transfer could not be queued",
                            session,
                            finalized.ppgCount,
                            finalized.imuCount,
                            activeStartNs,
                            finalized.warnings + "Watch file transfer could not be queued",
                            finalized.ppgRateHz,
                            finalized.imuRateHz,
                        )
                    }
                    activeSessionId = null
                    activeStartNs = null
                    mainExecutor.execute {
                        stopForeground(STOP_FOREGROUND_REMOVE)
                        stopSelf()
                    }
                }
            }
            mainHandler.postDelayed(
                { finishTransfer(false) },
                FILE_TRANSFER_QUEUE_TIMEOUT_MS,
            )
            sender.sendFinalFiles(session, finalized) { success ->
                finishTransfer(success)
            }
        }.start()
    }

    private fun notification(text: String) = NotificationCompat.Builder(this, CHANNEL_ID)
        .setSmallIcon(com.example.hrpapp.R.mipmap.ic_launcher)
        .setContentTitle("HRP recording")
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

    companion object {
        const val ACTION_START = "com.example.hrpapp.action.START"
        const val ACTION_STOP = "com.example.hrpapp.action.STOP"
        const val EXTRA_SESSION_ID = "session_id"
        const val EXTRA_START_NS = "start_ns"
        private const val CHANNEL_ID = "hrp_watch_recording"
        private const val NOTIFICATION_ID = 201
        private const val FILE_TRANSFER_QUEUE_TIMEOUT_MS = 30_000L
    }
}
