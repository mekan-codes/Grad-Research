package com.researchlogger.phone;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.*;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.graphics.Typeface;
import android.widget.*;
import androidx.core.content.ContextCompat;
import com.researchlogger.phone.live.LiveHeartRateActivity;
import com.researchlogger.phone.recording.RecordingForegroundService;
import com.researchlogger.phone.storage.PublicSessionExporter;
import com.researchlogger.protocol.ProtocolPlan;
import com.researchlogger.protocol.ProtocolPanel;
import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;
import org.json.JSONObject;

public final class MainActivity extends Activity {
    private TextView watch, polar, elapsed, ppg, imu, ecg, status, detail, folder, session;
    private ProtocolPanel protocol;
    private final TextView[] stages = new TextView[6];
    private LinearLayout savedSessions;
    private Button recordButton, stopButton;
    private boolean wasRecording;
    private ScrollView screen;
    private int displayedStage = -1;
    private String activeSessionId = "";
    private final ExecutorService sessionReader = Executors.newSingleThreadExecutor();

    private final BroadcastReceiver stateReceiver = new BroadcastReceiver() {
        @Override public void onReceive(Context context, Intent intent) {
            boolean recording = intent.getBooleanExtra("recording", false);
            boolean stopping = intent.getBooleanExtra("stopping", false);
            String id = intent.getStringExtra("session_id");
            activeSessionId = recording && id != null ? id : "";
            long time = intent.getLongExtra("protocol_elapsed_ms", 0L);
            protocol.render(recording, stopping, time, id != null && !id.isEmpty());
            session.setText(id == null || id.isEmpty() ? "NEW SESSION  /  30 MINUTES" : id.replace("session_", "SESSION  /  "));
            elapsed.setText("TOTAL  " + ProtocolPlan.clock(time) + "  /  30:00");
            watch.setText("WATCH  /  " + intent.getStringExtra("watch"));
            polar.setText("POLAR H10  /  " + intent.getStringExtra("polar"));
            stream(ppg, "PPG", intent); stream(imu, "IMU", intent); stream(ecg, "ECG", intent);
            status.setText(intent.getStringExtra("collection_status")); detail.setText(intent.getStringExtra("status"));
            folder.setText(intent.getStringExtra("folder"));
            recordButton.setEnabled(!recording); stopButton.setEnabled(recording && !stopping);
            recordButton.setText(recording ? "Recording" : "Record session");
            int current = ProtocolPlan.stage(time);
            if (recording && (!wasRecording || current != displayedStage)) screen.post(() -> screen.smoothScrollTo(0, 0));
            displayedStage = current;
            for (int i = 0; i < 6; i++) {
                boolean done = time >= (i + 1) * ProtocolPlan.STAGE_MS;
                boolean active = recording && !stopping && i == current;
                stages[i].setText(String.format(Locale.US, "%02d–%02d  %s  %s", i * 5, (i + 1) * 5,
                        done ? "✓" : active ? "●" : "○", ProtocolPlan.title(i)));
                stages[i].setTextColor(active ? ProtocolPanel.MINT : done ? ProtocolPanel.MUTED : ProtocolPanel.WHITE);
                stages[i].setBackground(ProtocolPanel.surface(active ? ProtocolPanel.CARD : ProtocolPanel.INK, dp(12)));
            }
            if (wasRecording && !recording) loadSessions();
            wasRecording = recording;
        }
    };

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().setStatusBarColor(ProtocolPanel.INK); getWindow().setNavigationBarColor(ProtocolPanel.INK);
        getWindow().getDecorView().setSystemUiVisibility(0);
        setContentView(buildUi()); requestNeededPermissions();
    }
    @Override protected void onStart() {
        super.onStart();
        IntentFilter filter = new IntentFilter(RecordingForegroundService.ACTION_STATE);
        ContextCompat.registerReceiver(this, stateReceiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED);
        send(RecordingForegroundService.ACTION_REFRESH); loadSessions();
    }
    @Override protected void onStop() { unregisterReceiver(stateReceiver); super.onStop(); }
    @Override protected void onDestroy() { sessionReader.shutdownNow(); super.onDestroy(); }

    private ScrollView buildUi() {
        ScrollView scroll = new ScrollView(this); screen = scroll; scroll.setFillViewport(true); scroll.setBackgroundColor(ProtocolPanel.INK);
        LinearLayout root = column(); root.setPadding(dp(20), dp(28), dp(20), dp(32)); scroll.addView(root);
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            scroll.setPadding(0, insets.getSystemWindowInsetTop(), 0, insets.getSystemWindowInsetBottom());
            root.setPadding(dp(20), dp(16), dp(20), dp(24));
            return insets;
        });
        line(root, "RESEARCH LOGGER  /  FIELD SESSION", 11, ProtocolPanel.MINT);
        TextView heading = line(root, "Record a session", 27, ProtocolPanel.WHITE); heading.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout liveLink = row();
        liveLink.addView(button("Live heart rate  ↗",
                () -> startActivity(new Intent(this, LiveHeartRateActivity.class)), false));
        root.addView(liveLink);
        TextView jump = line(root, "Saved sessions  ↗", 15, ProtocolPanel.MINT);
        jump.setMinHeight(dp(48)); jump.setOnClickListener(v -> scroll.smoothScrollTo(0, savedSessions.getTop() - dp(60)));
        session = line(root, "NEW SESSION  /  30 MINUTES", 12, ProtocolPanel.MUTED);
        protocol = new ProtocolPanel(this, false);
        LinearLayout.LayoutParams card = new LinearLayout.LayoutParams(-1, -2); card.topMargin = dp(16); card.bottomMargin = dp(12); root.addView(protocol, card);
        elapsed = line(root, "TOTAL  00:00  /  30:00", 13, ProtocolPanel.MINT);
        LinearLayout controls = row();
        recordButton = button("Record session", () -> send(RecordingForegroundService.ACTION_START), true);
        stopButton = button("Stop & save", () -> new AlertDialog.Builder(this).setTitle("Finish this recording?")
                .setMessage("The session and all collected sensor data will be saved.")
                .setPositiveButton("Stop & save", (d, w) -> send(RecordingForegroundService.ACTION_STOP)).setNegativeButton("Keep recording", null).show(), false);
        stopButton.setEnabled(false); controls.addView(recordButton); controls.addView(stopButton); root.addView(controls);
        line(root, "YOUR PROTOCOL  /  AUTOMATIC", 12, ProtocolPanel.ORANGE);
        for (int i = 0; i < 6; i++) {
            stages[i] = line(root, String.format(Locale.US, "%02d–%02d  ○  %s", i * 5, (i + 1) * 5, ProtocolPlan.title(i)), 16, ProtocolPanel.WHITE);
            stages[i].setPadding(dp(12), dp(12), dp(12), dp(12));
        }
        line(root, "Both devices vibrate when the activity changes. At 30 minutes, stop when ready.", 13, ProtocolPanel.MUTED);
        line(root, "LIVE SIGNALS", 12, ProtocolPanel.ORANGE);
        ppg = line(root, "PPG  /  Waiting for samples", 15, ProtocolPanel.WHITE);
        imu = line(root, "IMU  /  Waiting for samples", 15, ProtocolPanel.WHITE);
        ecg = line(root, "ECG  /  Waiting for samples", 15, ProtocolPanel.WHITE);
        watch = line(root, "WATCH  /  Checking connection", 13, ProtocolPanel.MUTED);
        polar = line(root, "POLAR H10  /  Checking connection", 13, ProtocolPanel.MUTED);
        LinearLayout connections = row();
        connections.addView(button("Check watch", () -> send(RecordingForegroundService.ACTION_REFRESH), false));
        connections.addView(button("Connect H10", () -> send(RecordingForegroundService.ACTION_CONNECT_POLAR), false)); root.addView(connections);
        status = line(root, "Ready to connect", 15, ProtocolPanel.MINT); detail = line(root, "", 13, ProtocolPanel.MUTED);
        line(root, "SAVED SESSIONS", 12, ProtocolPanel.ORANGE); savedSessions = column(); root.addView(savedSessions);
        LinearLayout tools = row(); tools.addView(button("Export sessions", () -> send(RecordingForegroundService.ACTION_EXPORT), false));
        tools.addView(button("Pilot check", () -> send(RecordingForegroundService.ACTION_VALIDATE), false)); root.addView(tools);
        folder = line(root, PublicSessionExporter.DISPLAY_FOLDER, 12, ProtocolPanel.MUTED); return scroll;
    }

    private void loadSessions() {
        String currentSession = activeSessionId;
        sessionReader.execute(() -> {
            ArrayList<String[]> rows = new ArrayList<>();
            try {
                File[] folders = PublicSessionExporter.privateSessionsFolder(this).listFiles(File::isDirectory);
                if (folders != null) {
                    Arrays.sort(folders, (a, b) -> {
                        boolean aSession = a.getName().matches("session_[0-9]{8}_[0-9]{6}");
                        boolean bSession = b.getName().matches("session_[0-9]{8}_[0-9]{6}");
                        return aSession == bSession ? b.getName().compareTo(a.getName()) : aSession ? -1 : 1;
                    });
                    for (File f : folders) {
                        String summary = new File(f, ".session_closed").isFile() ? "Saved"
                                : f.getName().equals(currentSession) ? "Recording / saving" : "Not finalized";
                        String info = f.getAbsolutePath();
                        try {
                            JSONObject meta = new JSONObject(new String(Files.readAllBytes(new File(f, "metadata.json").toPath()), java.nio.charset.StandardCharsets.UTF_8));
                            JSONObject counts = meta.optJSONObject("sample_counts");
                            if (counts != null) summary += String.format(Locale.US, "  ·  PPG %,d / IMU %,d / ECG %,d", counts.optLong("watch_ppg"), counts.optLong("watch_imu"), counts.optLong("polar_ecg"));
                            info += "\n\n" + meta.toString(2);
                        } catch (Exception ignored) {}
                        rows.add(new String[]{f.getName(), summary, info});
                    }
                }
            } catch (Exception e) { rows.add(new String[]{"Storage unavailable", "Open the app again to refresh saved sessions.", e.getMessage()}); }
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                savedSessions.removeAllViews();
                if (rows.isEmpty()) line(savedSessions, "Your recordings will appear here.", 14, ProtocolPanel.MUTED);
                for (String[] entry : rows) {
                    TextView item = line(savedSessions, entry[0].replace("session_", "") + "\n" + entry[1], 14, ProtocolPanel.WHITE);
                    item.setPadding(dp(14), dp(14), dp(14), dp(14)); item.setBackground(ProtocolPanel.surface(ProtocolPanel.CARD, dp(14)));
                    LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2); params.topMargin = dp(8); item.setLayoutParams(params);
                    item.setOnClickListener(v -> new AlertDialog.Builder(this).setTitle(entry[0]).setMessage(entry[2]).setPositiveButton("Done", null).show());
                }
            });
        });
    }
    private void stream(TextView view, String name, Intent state) {
        String key = name.toLowerCase(Locale.US);
        view.setText(String.format(Locale.US, "%s  /  %,d samples  ·  %.1f Hz", name, state.getLongExtra(key + "_count", 0), state.getDoubleExtra(key + "_hz", 0)));
    }
    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }
    private LinearLayout column() { LinearLayout v = new LinearLayout(this); v.setOrientation(LinearLayout.VERTICAL); return v; }
    private LinearLayout row() { LinearLayout v = new LinearLayout(this); v.setOrientation(LinearLayout.HORIZONTAL); v.setPadding(0, dp(8), 0, dp(14)); return v; }
    private TextView line(LinearLayout parent, String value, int sp, int color) {
        TextView v = new TextView(this); v.setText(value); v.setTextSize(sp); v.setTextColor(color); v.setPadding(0, dp(8), 0, dp(8)); parent.addView(v); return v;
    }
    private Button button(String label, Runnable action, boolean primary) {
        Button b = new Button(this); b.setText(label); b.setAllCaps(false); b.setTextSize(14); b.setMinHeight(dp(52));
        b.setTextColor(primary ? ProtocolPanel.INK : ProtocolPanel.WHITE); b.setBackgroundTintList(android.content.res.ColorStateList.valueOf(primary ? ProtocolPanel.MINT : ProtocolPanel.CARD));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(0, -2, 1); params.setMargins(dp(3), 0, dp(3), 0); b.setLayoutParams(params); b.setOnClickListener(v -> action.run()); return b;
    }
    private void send(String action) {
        Intent intent = RecordingForegroundService.command(this, action);
        if (RecordingForegroundService.ACTION_START.equals(action) && Build.VERSION.SDK_INT >= 26) startForegroundService(intent);
        else startService(intent);
    }
    private void requestNeededPermissions() {
        ArrayList<String> permissions = new ArrayList<>();
        if (Build.VERSION.SDK_INT >= 31) { addIfMissing(permissions, Manifest.permission.BLUETOOTH_SCAN); addIfMissing(permissions, Manifest.permission.BLUETOOTH_CONNECT); }
        else {
            addIfMissing(permissions, Manifest.permission.ACCESS_COARSE_LOCATION);
            addIfMissing(permissions, Manifest.permission.ACCESS_FINE_LOCATION);
        }
        if (Build.VERSION.SDK_INT >= 33) addIfMissing(permissions, Manifest.permission.POST_NOTIFICATIONS);
        if (Build.VERSION.SDK_INT <= 28) addIfMissing(permissions, Manifest.permission.WRITE_EXTERNAL_STORAGE);
        if (!permissions.isEmpty()) requestPermissions(permissions.toArray(new String[0]), 7);
    }
    private void addIfMissing(ArrayList<String> permissions, String permission) {
        if (checkSelfPermission(permission) != PackageManager.PERMISSION_GRANTED) permissions.add(permission);
    }
}
