package com.example.hrpapp.mobile

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import com.example.hrpapp.mobile.recording.PhoneRecordingService
import com.example.hrpapp.mobile.recording.SessionExporter
import com.example.hrpapp.mobile.recording.SessionStore
import java.time.ZoneId
import java.time.format.DateTimeFormatter

class MainActivity : ComponentActivity() {
    private val handler = Handler(Looper.getMainLooper())
    private lateinit var polarId: EditText
    private lateinit var watchStatus: TextView
    private lateinit var polarStatus: TextView
    private lateinit var elapsed: TextView
    private lateinit var ppg: TextView
    private lateinit var imu: TextView
    private lateinit var ecg: TextView
    private lateinit var eventStatus: TextView
    private lateinit var start: Button
    private lateinit var stop: Button
    private var pendingStart = false

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { grants ->
        if (pendingStart && grants.values.all { it }) startSession()
        pendingStart = false
    }
    private val exportLauncher = registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@registerForActivityResult
        runCatching {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
        }
        val id = SessionStore(this).latestSessionId()
        if (id == null) toast("내보낼 세션이 없습니다") else {
            Thread {
                val result = SessionExporter(this).export(id, uri)
                runOnUiThread { toast(result.fold({ "내보내기 완료: $id" }, { "내보내기 실패: ${it.message}" })) }
            }.start()
        }
    }

    private val ticker = object : Runnable {
        override fun run() {
            updateUi()
            handler.postDelayed(this, 1_000L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(buildUi())
        handler.post(ticker)
    }

    override fun onDestroy() {
        handler.removeCallbacks(ticker)
        super.onDestroy()
    }

    private fun buildUi(): View {
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(36, 36, 36, 48)
        }
        content.addView(TextView(this).apply {
            text = "HRP Research Recorder"
            textSize = 24f
            setTypeface(typeface, Typeface.BOLD)
        })
        polarId = EditText(this).apply {
            hint = "Polar H10 device ID (optional; blank = auto-connect)"
            setText(getSharedPreferences("hrp_ui", MODE_PRIVATE).getString("polar_id", ""))
        }
        content.addView(polarId)
        watchStatus = statusView(content, "Watch: checking")
        polarStatus = statusView(content, "Polar H10: disconnected")
        elapsed = statusView(content, "Elapsed: 00:00:00")
        ppg = statusView(content, "PPG: 0 · 0.00 Hz")
        imu = statusView(content, "IMU: 0 · 0.00 Hz")
        ecg = statusView(content, "ECG: 0 · 0.00 Hz")

        val controls = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        start = button("Start") { ensurePermissionsAndStart() }
        stop = button("Stop") {
            sendAction(PhoneRecordingService.ACTION_STOP)
            toast("Stopping Polar ECG and draining the final Watch PPG batch")
        }
        val export = button("Export") {
            if (uiPrefs().getBoolean("recording", false)) toast("Stop 후 내보내세요") else exportLauncher.launch(null)
        }
        controls.addView(start, weighted())
        controls.addView(stop, weighted())
        controls.addView(export, weighted())
        content.addView(controls)
        content.addView(TextView(this).apply {
            text = "Event markers"
            textSize = 18f
            setPadding(0, 28, 0, 8)
        })
        eventStatus = statusView(content, "Last marker: none (session_events.csv)")
        listOf("Rest", "Walk", "Run", "Motion", "Recovery", "Custom")
            .chunked(3)
            .forEach { labels ->
                val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
                labels.forEach { label -> row.addView(button(label) { markEvent(label) }, weighted()) }
                content.addView(row)
            }
        return ScrollView(this).apply { addView(content) }
    }

    private fun ensurePermissionsAndStart() {
        val required = buildList {
            if (Build.VERSION.SDK_INT >= 31) {
                add(Manifest.permission.BLUETOOTH_SCAN)
                add(Manifest.permission.BLUETOOTH_CONNECT)
            } else {
                add(Manifest.permission.ACCESS_FINE_LOCATION)
            }
            if (Build.VERSION.SDK_INT >= 33) add(Manifest.permission.POST_NOTIFICATIONS)
        }.filter { ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED }
        if (required.isEmpty()) startSession() else {
            pendingStart = true
            permissionLauncher.launch(required.toTypedArray())
        }
    }

    private fun startSession() {
        if (
            uiPrefs().getBoolean("recording", false) ||
            uiPrefs().getBoolean("stopping", false)
        ) return
        val id = "session_" + DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss")
            .withZone(ZoneId.systemDefault()).format(java.time.Instant.now())
        val startNs = System.currentTimeMillis() * 1_000_000L
        val deviceId = polarId.text.toString().trim()
        uiPrefs().edit().putString("polar_id", deviceId).apply()
        ContextCompat.startForegroundService(
            this,
            Intent(this, PhoneRecordingService::class.java).apply {
                action = PhoneRecordingService.ACTION_START
                putExtra(PhoneRecordingService.EXTRA_SESSION_ID, id)
                putExtra(PhoneRecordingService.EXTRA_START_NS, startNs)
                putExtra(PhoneRecordingService.EXTRA_POLAR_ID, deviceId)
            },
        )
    }

    private fun markEvent(label: String) {
        if (!uiPrefs().getBoolean("recording", false)) {
            toast("기록 중에만 이벤트를 추가할 수 있습니다")
            return
        }
        sendAction(PhoneRecordingService.ACTION_EVENT) { putExtra(PhoneRecordingService.EXTRA_LABEL, label) }
        toast("$label marker sent — session_events.csv")
    }

    private fun sendAction(actionName: String, extras: Intent.() -> Unit = {}) {
        startService(Intent(this, PhoneRecordingService::class.java).apply { action = actionName; extras() })
    }

    private fun updateUi() {
        val prefs = uiPrefs()
        val recording = prefs.getBoolean("recording", false)
        val stopping = prefs.getBoolean("stopping", false)
        val startNs = prefs.getLong("start_ns", 0L)
        val endNs = if (recording) System.currentTimeMillis() * 1_000_000L else prefs.getLong("stop_ns", startNs)
        val seconds = ((endNs - startNs).coerceAtLeast(0L) / 1_000_000_000.0)
        val ppgCount = prefs.getLong("ppg_count", 0)
        val imuCount = prefs.getLong("imu_count", 0)
        val ecgCount = prefs.getLong("ecg_count", 0)
        val ppgRateHz = prefs.getFloat("ppg_rate_hz", 0f)
        val imuRateHz = prefs.getFloat("imu_rate_hz", 0f)
        val ecgRateHz = prefs.getFloat("ecg_rate_hz", 0f)
        val eventCount = prefs.getLong("event_count", 0)
        val lastEvent = prefs.getString("last_event", "").orEmpty()
        val watchStatusAgeMs = System.currentTimeMillis() - prefs.getLong("watch_status_received_ms", 0L)
        val watchStale = recording && watchStatusAgeMs > WATCH_STATUS_STALE_MS
        val watchSuffix = if (watchStale) {
            " · status stale; recording may still continue on watch"
        } else {
            ""
        }
        watchStatus.text = (
            "Watch: ${prefs.getString("watch_state", "disconnected")} · " +
                "${prefs.getString("watch_detail", "")}$watchSuffix"
            ).trimEnd(' ', '·')
        val polarVerified = prefs.getBoolean("polar_ecg_verified", false)
        val polarBleConnected = prefs.getBoolean("polar_ble_connected", false)
        val polarVerification = when {
            polarVerified -> " · ECG samples verified"
            polarBleConnected -> " · BLE only; waiting for ECG samples"
            else -> ""
        }
        polarStatus.text = "Polar H10: ${prefs.getString("polar_state", "disconnected")}$polarVerification"
        elapsed.text = "Elapsed: ${formatElapsed(seconds.toLong())}"
        ppg.text = "PPG: $ppgCount · ${"%.2f".format(ppgRateHz)} Hz"
        imu.text = "IMU: $imuCount · ${"%.2f".format(imuRateHz)} Hz"
        ecg.text = "ECG: $ecgCount · ${"%.2f".format(ecgRateHz)} Hz"
        eventStatus.text = if (lastEvent.isBlank()) {
            "Last marker: none (session_events.csv)"
        } else {
            "Last marker: $lastEvent · saved $eventCount (session_events.csv)"
        }
        start.isEnabled = !recording && !stopping
        stop.isEnabled = recording && !stopping
    }

    private fun statusView(parent: LinearLayout, initial: String) = TextView(this).apply {
        text = initial
        textSize = 16f
        setPadding(0, 12, 0, 4)
        parent.addView(this)
    }

    private fun button(label: String, action: () -> Unit) = Button(this).apply {
        text = label
        setOnClickListener { action() }
    }

    private fun weighted() = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    private fun uiPrefs() = getSharedPreferences("hrp_ui", MODE_PRIVATE)
    private fun formatElapsed(total: Long) = "%02d:%02d:%02d".format(total / 3600, total / 60 % 60, total % 60)
    private fun toast(message: String) = Toast.makeText(this, message, Toast.LENGTH_LONG).show()

    private companion object {
        private const val WATCH_STATUS_STALE_MS = 15_000L
    }
}
