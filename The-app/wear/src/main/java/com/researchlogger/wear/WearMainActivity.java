package com.researchlogger.wear;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.*;
import android.content.pm.PackageManager;
import android.os.*;
import android.view.Gravity;
import android.widget.*;
import androidx.core.content.ContextCompat;
import com.researchlogger.wear.comm.PhoneMessageClient;
import com.researchlogger.wear.protocol.WearProtocol;
import com.researchlogger.wear.recording.WatchRecordingService;
import com.researchlogger.wear.ui.ProtocolState;
import com.researchlogger.protocol.ProtocolPanel;
import com.researchlogger.protocol.ProtocolPlan;
import org.json.JSONObject;
import java.util.ArrayList;
import java.util.Locale;

public final class WearMainActivity extends Activity {
    private static final String ADDITIONAL_HEALTH_PERMISSION =
            "com.samsung.android.hardware.sensormanager.permission.READ_ADDITIONAL_HEALTH_DATA";
    private PhoneMessageClient phoneClient;
    private ProtocolPanel panel;
    private ScrollView scroll;
    private TextView total, signals, connection;
    private Button start, stop;
    private int lastStage = -1;
    private String lastSession = "";
    private boolean resumed;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable refresh = new Runnable() {
        @Override public void run() {
            if (!resumed) return;
            render(ProtocolState.cached(WearMainActivity.this));
            handler.postDelayed(this, 1000L);
        }
    };
    private final BroadcastReceiver stateReceiver = new BroadcastReceiver() {
        @Override public void onReceive(Context context, Intent intent) {
            render(intent.getStringExtra(WatchRecordingService.EXTRA_STATE_JSON));
        }
    };
    @Override protected void onCreate(Bundle state) {
        super.onCreate(state); phoneClient = new PhoneMessageClient(this);
        setContentView(buildUi()); requestNeededPermissions();
    }
    @Override protected void onStart() {
        super.onStart();
        IntentFilter filter = new IntentFilter(WatchRecordingService.ACTION_PHONE_STATE);
        ContextCompat.registerReceiver(this, stateReceiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED);
        resumed = true; handler.post(refresh);
    }
    @Override protected void onStop() {
        resumed = false; handler.removeCallbacks(refresh); unregisterReceiver(stateReceiver); super.onStop();
    }
    @Override protected void onDestroy() { phoneClient.shutdown(); super.onDestroy(); }
    private void render(String state) {
        try {
            JSONObject json = new JSONObject(state == null ? "{}" : state);
            boolean recording = json.optBoolean("recording");
            boolean stopping = json.optBoolean("stopping");
            String session = json.optString("session_id", "");
            long elapsed = json.optLong("protocol_elapsed_ms");
            int stage = json.optInt("protocol_stage", -1);
            panel.render(recording, stopping, elapsed, !session.isEmpty());
            total.setText("TOTAL  " + ProtocolPlan.clock(elapsed) + " / 30:00");
            signals.setText(String.format(Locale.US, "PPG %,d  ·  IMU %,d\nECG %,d", json.optLong("ppg_count"), json.optLong("imu_count"), json.optLong("ecg_count")));
            boolean live = WatchRecordingService.isLiveStreaming();
            connection.setText(live ? "Live PPG · Streaming to phone"
                    : json.optString("collection_status", "Open the phone app to connect") + "\n" + json.optString("polar", "") + "\n" + session);
            start.setEnabled(!recording && !live); stop.setEnabled(recording && !stopping && !live);
            if (recording && (stage != lastStage || !session.equals(lastSession))) scroll.smoothScrollTo(0, 0);
            lastStage = stage; lastSession = session;
        } catch (Exception ignored) {}
    }
    private ScrollView buildUi() {
        scroll = new ScrollView(this); scroll.setVerticalScrollBarEnabled(false); scroll.setBackgroundColor(android.graphics.Color.BLACK); scroll.setFillViewport(true);
        LinearLayout root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL);
        root.setGravity(Gravity.CENTER_HORIZONTAL); root.setPadding(dp(28), dp(30), dp(28), dp(38)); scroll.addView(root);
        panel = new ProtocolPanel(this, true); root.addView(panel, new LinearLayout.LayoutParams(-1, -2));
        total = line(root, "TOTAL  00:00 / 30:00", 12, ProtocolPanel.MINT);
        start = button("Record session", () -> command("start")); root.addView(start);
        stop = button("Stop & save", () -> new AlertDialog.Builder(this).setTitle("Finish recording?")
                .setPositiveButton("Save", (d, w) -> command("stop")).setNegativeButton("Continue", null).show());
        stop.setEnabled(false); root.addView(stop);
        line(root, "30 MIN / SIX ACTIVITIES", 11, ProtocolPanel.ORANGE);
        for (int i = 0; i < 6; i++) line(root, String.format(Locale.US, "%d–%d  %s", i * 5, (i + 1) * 5, ProtocolPlan.title(i)), 13, ProtocolPanel.WHITE);
        signals = line(root, "Waiting for samples", 12, ProtocolPanel.MUTED);
        connection = line(root, "Open the phone app to connect", 12, ProtocolPanel.MUTED);
        root.addView(button("Pilot check", () -> command("validate")));
        return scroll;
    }
    private TextView line(LinearLayout root, String value, int size, int color) {
        TextView v = new TextView(this); v.setText(value); v.setTextSize(size); v.setTextColor(color);
        v.setGravity(Gravity.CENTER); v.setPadding(0, dp(6), 0, dp(6)); root.addView(v); return v;
    }
    private Button button(String value, Runnable action) {
        Button b = new Button(this); b.setText(value); b.setTextSize(13); b.setAllCaps(false); b.setMinHeight(dp(48));
        b.setTextColor(ProtocolPanel.INK); b.setBackgroundTintList(android.content.res.ColorStateList.valueOf(ProtocolPanel.MINT));
        b.setLayoutParams(new LinearLayout.LayoutParams(-1, -2)); b.setOnClickListener(v -> action.run()); return b;
    }
    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }
    private void command(String action) {
        try { phoneClient.send(WearProtocol.PHONE_COMMAND, new JSONObject().put("action", action).toString()); }
        catch (Exception ignored) {}
    }
    private void requestNeededPermissions() {
        ArrayList<String> permissions = new ArrayList<>();
        addIfMissing(permissions, Build.VERSION.SDK_INT >= 36
                ? ADDITIONAL_HEALTH_PERMISSION : Manifest.permission.BODY_SENSORS);
        addIfMissing(permissions, Manifest.permission.ACTIVITY_RECOGNITION);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            addIfMissing(permissions, Manifest.permission.POST_NOTIFICATIONS);
        }
        if (!permissions.isEmpty()) {
            requestPermissions(permissions.toArray(new String[0]), 8);
        }
    }

    private void addIfMissing(ArrayList<String> permissions, String permission) {
        if (checkSelfPermission(permission) != PackageManager.PERMISSION_GRANTED) {
            permissions.add(permission);
        }
    }

}
