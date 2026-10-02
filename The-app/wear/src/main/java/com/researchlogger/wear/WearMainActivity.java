package com.researchlogger.wear;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import com.researchlogger.wear.comm.PhoneMessageClient;
import com.researchlogger.wear.protocol.WearProtocol;
import com.researchlogger.wear.recording.WatchRecordingService;

import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Locale;

/** Standalone watch-screen controls so a session can be run and monitored without the phone in hand. */
public final class WearMainActivity extends Activity {
    private static final String ADDITIONAL_HEALTH_PERMISSION =
            "com.samsung.android.hardware.sensormanager.permission.READ_ADDITIONAL_HEALTH_DATA";
    private PhoneMessageClient phoneClient;

    private TextView phoneStatus;
    private TextView watchStatus;
    private TextView polarStatus;
    private TextView elapsed;
    private TextView ppg;
    private TextView imu;
    private TextView ecg;

    private final BroadcastReceiver stateReceiver = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            try {
                JSONObject json = new JSONObject(intent.getStringExtra(WatchRecordingService.EXTRA_STATE_JSON));
                phoneStatus.setText("Phone: " + json.optString("collection_status", "unknown")
                        + "\n" + json.optString("status", ""));
                watchStatus.setText("Watch: " + json.optString("watch", "not connected"));
                polarStatus.setText("Polar H10: " + json.optString("polar", "not connected"));
                elapsed.setText("Session elapsed: " + formatElapsed(json.optLong("elapsed_ms", 0L)));
                ppg.setText(String.format(Locale.US, "PPG: %d samples, %.2f Hz",
                        json.optLong("ppg_count", 0L), json.optDouble("ppg_hz", 0.0)));
                imu.setText(String.format(Locale.US, "IMU: %d samples, %.2f Hz",
                        json.optLong("imu_count", 0L), json.optDouble("imu_hz", 0.0)));
                ecg.setText(String.format(Locale.US, "ECG: %d samples, %.2f Hz",
                        json.optLong("ecg_count", 0L), json.optDouble("ecg_hz", 0.0)));
            } catch (Exception ignored) {
            }
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        phoneClient = new PhoneMessageClient(this);
        requestNeededPermissions();
        setContentView(buildUi());
    }

    @Override
    protected void onStart() {
        super.onStart();
        IntentFilter filter = new IntentFilter(WatchRecordingService.ACTION_PHONE_STATE);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(stateReceiver, filter, RECEIVER_NOT_EXPORTED);
        } else {
            registerReceiver(stateReceiver, filter);
        }
    }

    @Override
    protected void onStop() {
        unregisterReceiver(stateReceiver);
        super.onStop();
    }

    @Override
    protected void onDestroy() {
        phoneClient.shutdown();
        super.onDestroy();
    }

    private ScrollView buildUi() {
        ScrollView scroll = new ScrollView(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(20, 20, 20, 20);
        scroll.addView(root, new ScrollView.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT));

        root.addView(text("Research Logger", 18, true));

        LinearLayout controls = row();
        controls.addView(button("Start", () -> command("start", null)));
        controls.addView(button("Stop", () -> command("stop", null)));
        controls.addView(button("Pilot check", () -> command("validate", null)));
        root.addView(controls);

        LinearLayout events1 = row();
        events1.addView(button("Rest 1", () -> command("event", "REST_1")));
        events1.addView(button("Reading", () -> command("event", "READING")));
        events1.addView(button("Standing", () -> command("event", "STANDING")));
        root.addView(events1);

        LinearLayout events2 = row();
        events2.addView(button("Wrist motion", () -> command("event", "WRIST_MOTION")));
        events2.addView(button("Typing", () -> command("event", "TYPING")));
        events2.addView(button("Walk", () -> command("event", "WALK")));
        root.addView(events2);

        LinearLayout events3 = row();
        events3.addView(button("Brisk walk", () -> command("event", "BRISK_WALK")));
        events3.addView(button("Recovery", () -> command("event", "RECOVERY")));
        events3.addView(button("Final rest", () -> command("event", "REST_2")));
        root.addView(events3);

        LinearLayout events4 = row();
        events4.addView(button("Free living", () -> command("event", "FREE_LIVING")));
        events4.addView(button("Custom", this::customEvent));
        root.addView(events4);

        // Status readout goes below the controls, not above, so its variable length
        // (the ECG count grows into more digits over a multi-hour session and can
        // wrap to an extra line) never shifts the buttons a tap was aimed at.
        phoneStatus = addLine(root, "Phone: unknown");
        watchStatus = addLine(root, "Watch: not connected");
        polarStatus = addLine(root, "Polar H10: not connected");
        elapsed = addLine(root, "Session elapsed: 00:00:00");
        ppg = addLine(root, "PPG: 0 samples, 0.00 Hz");
        imu = addLine(root, "IMU: 0 samples, 0.00 Hz");
        ecg = addLine(root, "ECG: 0 samples, 0.00 Hz");

        return scroll;
    }

    private TextView addLine(LinearLayout root, String value) {
        TextView view = text(value, 14, false);
        root.addView(view);
        return view;
    }

    private TextView text(String value, int sp, boolean bold) {
        TextView view = new TextView(this);
        view.setText(value);
        view.setTextSize(sp);
        view.setGravity(Gravity.START);
        view.setPadding(0, 6, 0, 6);
        if (bold) {
            view.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        }
        return view;
    }

    private LinearLayout row() {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, 6, 0, 6);
        return row;
    }

    private Button button(String label, Runnable action) {
        Button button = new Button(this);
        button.setText(label);
        button.setAllCaps(false);
        button.setTextSize(11);
        button.setOnClickListener(view -> action.run());
        button.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        return button;
    }

    private void customEvent() {
        EditText input = new EditText(this);
        input.setSingleLine(true);
        new AlertDialog.Builder(this)
                .setTitle("Custom event")
                .setView(input)
                .setPositiveButton("Save", (dialog, which) -> {
                    String label = input.getText().toString().trim();
                    command("event", label.isEmpty() ? "Custom" : label);
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void command(String action, String label) {
        try {
            JSONObject json = new JSONObject().put("action", action);
            if (label != null) {
                json.put("label", label);
            }
            phoneClient.send(WearProtocol.PHONE_COMMAND, json.toString());
        } catch (Exception ignored) {
        }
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

    private static String formatElapsed(long ms) {
        long seconds = ms / 1000L;
        long h = seconds / 3600L;
        long m = (seconds % 3600L) / 60L;
        long s = seconds % 60L;
        return String.format(Locale.US, "%02d:%02d:%02d", h, m, s);
    }
}
