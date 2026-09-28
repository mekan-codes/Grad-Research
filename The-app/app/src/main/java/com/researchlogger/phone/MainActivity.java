package com.researchlogger.phone;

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

import com.researchlogger.phone.recording.RecordingForegroundService;

import java.util.ArrayList;
import java.util.Locale;

public final class MainActivity extends Activity {
    private TextView watchStatus;
    private TextView polarStatus;
    private TextView elapsed;
    private TextView ppg;
    private TextView imu;
    private TextView ecg;
    private TextView status;
    private TextView detail;
    private TextView folder;

    private final BroadcastReceiver stateReceiver = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            watchStatus.setText("Watch: " + intent.getStringExtra("watch"));
            polarStatus.setText("Polar H10: " + intent.getStringExtra("polar"));
            elapsed.setText("Elapsed: " + formatElapsed(intent.getLongExtra("elapsed_ms", 0L)));
            ppg.setText(String.format(Locale.US, "PPG: %d samples, %.2f Hz",
                    intent.getLongExtra("ppg_count", 0L),
                    intent.getDoubleExtra("ppg_hz", 0.0)));
            imu.setText(String.format(Locale.US, "IMU: %d samples, %.2f Hz",
                    intent.getLongExtra("imu_count", 0L),
                    intent.getDoubleExtra("imu_hz", 0.0)));
            ecg.setText(String.format(Locale.US, "ECG: %d samples, %.2f Hz",
                    intent.getLongExtra("ecg_count", 0L),
                    intent.getDoubleExtra("ecg_hz", 0.0)));
            boolean recording = intent.getBooleanExtra("recording", false);
            boolean stopping = intent.getBooleanExtra("stopping", false);
            status.setText("Status: " + (stopping ? "Stopping"
                    : recording ? "Recording" : "Not recording"));
            detail.setText("Detail: " + intent.getStringExtra("status"));
            folder.setText("Export destination: " + intent.getStringExtra("folder"));
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestNeededPermissions();
        setContentView(buildUi());
    }

    @Override
    protected void onStart() {
        super.onStart();
        IntentFilter filter = new IntentFilter(RecordingForegroundService.ACTION_STATE);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(stateReceiver, filter, RECEIVER_NOT_EXPORTED);
        } else {
            registerReceiver(stateReceiver, filter);
        }
        send(RecordingForegroundService.ACTION_REFRESH, null);
    }

    @Override
    protected void onStop() {
        unregisterReceiver(stateReceiver);
        super.onStop();
    }

    private ScrollView buildUi() {
        ScrollView scroll = new ScrollView(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(28, 28, 28, 28);
        scroll.addView(root, new ScrollView.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT));

        TextView title = text("Research Logger", 24, true);
        root.addView(title);
        watchStatus = addLine(root, "Watch: not connected");
        polarStatus = addLine(root, "Polar H10: not connected");
        LinearLayout connections = row();
        connections.addView(button("Check watch", () -> send(RecordingForegroundService.ACTION_REFRESH, null)));
        connections.addView(button("Connect H10", () -> send(RecordingForegroundService.ACTION_CONNECT_POLAR, null)));
        root.addView(connections);
        elapsed = addLine(root, "Elapsed: 00:00:00");
        ppg = addLine(root, "PPG: 0 samples, 0.00 Hz");
        imu = addLine(root, "IMU: 0 samples, 0.00 Hz");
        ecg = addLine(root, "ECG: 0 samples, 0.00 Hz");

        LinearLayout controls = row();
        controls.addView(button("Start", () -> send(RecordingForegroundService.ACTION_START, null)));
        controls.addView(button("Stop", () -> send(RecordingForegroundService.ACTION_STOP, null)));
        controls.addView(button("Pilot check", () -> send(RecordingForegroundService.ACTION_VALIDATE, null)));
        root.addView(controls);

        TextView protocol = text(
                "Controlled protocol: 5 min each — Rest, Reading, Standing, Wrist motion, Typing, Walk, Brisk walk, Recovery, Final rest. Then mark Free living and continue normal activities for as long as planned.",
                15, false);
        root.addView(protocol);

        LinearLayout events1 = row();
        events1.addView(button("Rest 1", () -> event("REST_1")));
        events1.addView(button("Reading", () -> event("READING")));
        events1.addView(button("Standing", () -> event("STANDING")));
        root.addView(events1);

        LinearLayout events2 = row();
        events2.addView(button("Wrist motion", () -> event("WRIST_MOTION")));
        events2.addView(button("Typing", () -> event("TYPING")));
        events2.addView(button("Walk", () -> event("WALK")));
        root.addView(events2);

        LinearLayout events3 = row();
        events3.addView(button("Brisk walk", () -> event("BRISK_WALK")));
        events3.addView(button("Recovery", () -> event("RECOVERY")));
        events3.addView(button("Final rest", () -> event("REST_2")));
        root.addView(events3);

        LinearLayout events4 = row();
        events4.addView(button("Free living", () -> event("FREE_LIVING")));
        events4.addView(button("Export saved sessions", () -> send(RecordingForegroundService.ACTION_EXPORT, null)));
        events4.addView(button("Custom", this::customEvent));
        root.addView(events4);

        status = addLine(root, "Status: Checking session");
        detail = addLine(root, "Detail: Waiting for phone service");
        folder = addLine(root, "Export destination: Internal storage/Download/ResearchLogger");
        return scroll;
    }

    private TextView addLine(LinearLayout root, String value) {
        TextView view = text(value, 17, false);
        root.addView(view);
        return view;
    }

    private TextView text(String value, int sp, boolean bold) {
        TextView view = new TextView(this);
        view.setText(value);
        view.setTextSize(sp);
        view.setGravity(Gravity.START);
        view.setPadding(0, 8, 0, 8);
        if (bold) {
            view.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        }
        return view;
    }

    private LinearLayout row() {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, 10, 0, 10);
        return row;
    }

    private Button button(String label, Runnable action) {
        Button button = new Button(this);
        button.setText(label);
        button.setAllCaps(false);
        button.setOnClickListener(view -> action.run());
        button.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        return button;
    }

    private void event(String label) {
        send(RecordingForegroundService.ACTION_EVENT, label);
    }

    private void customEvent() {
        EditText input = new EditText(this);
        input.setSingleLine(true);
        new AlertDialog.Builder(this)
                .setTitle("Custom event")
                .setView(input)
                .setPositiveButton("Save", (dialog, which) -> {
                    String label = input.getText().toString().trim();
                    event(label.isEmpty() ? "Custom" : label);
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void send(String action, String label) {
        Intent intent = RecordingForegroundService.command(this, action);
        if (label != null) {
            intent.putExtra(RecordingForegroundService.EXTRA_LABEL, label);
        }
        if (RecordingForegroundService.ACTION_START.equals(action) && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(intent);
        } else {
            startService(intent);
        }
    }

    private void requestNeededPermissions() {
        ArrayList<String> permissions = new ArrayList<>();
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            addIfMissing(permissions, Manifest.permission.BLUETOOTH_SCAN);
            addIfMissing(permissions, Manifest.permission.BLUETOOTH_CONNECT);
        } else {
            addIfMissing(permissions, Manifest.permission.ACCESS_FINE_LOCATION);
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            addIfMissing(permissions, Manifest.permission.POST_NOTIFICATIONS);
        }
        if (Build.VERSION.SDK_INT <= Build.VERSION_CODES.P) {
            addIfMissing(permissions, Manifest.permission.WRITE_EXTERNAL_STORAGE);
        }
        if (!permissions.isEmpty()) {
            requestPermissions(permissions.toArray(new String[0]), 7);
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
