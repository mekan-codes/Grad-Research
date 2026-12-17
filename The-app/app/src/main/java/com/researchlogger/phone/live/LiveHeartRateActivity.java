package com.researchlogger.phone.live;

import android.Manifest;
import android.app.Activity;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import androidx.core.content.ContextCompat;

import com.researchlogger.phone.recording.RecordingForegroundService;

import java.util.ArrayDeque;

public final class LiveHeartRateActivity extends Activity {
    private static final int PAPER = 0xFFF5F3F0;
    private static final int WHITE = 0xFFFFFFFF;
    private static final int INK = 0xFF24211F;
    private static final int MUTED = 0xFF68615D;
    private static final int LINE = 0xFFE6E0DA;
    private static final int RED = 0xFFB33F34;
    private static final int PERMISSION_REQUEST = 21;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable clock = new Runnable() {
        @Override public void run() {
            render();
            handler.postDelayed(this, 1000);
        }
    };
    private final BroadcastReceiver receiver = new BroadcastReceiver() {
        @Override public void onReceive(Context context, Intent intent) { render(); }
    };

    private TextView reading;
    private TextView status;
    private TextView detail;
    private Button fullMode;
    private Button tinyMode;
    private Button startStop;
    private ProgressBar progress;
    private Trend trend;
    private boolean tiny;
    private boolean modelsAvailable;
    private boolean requesting;
    private String localError;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        // Android 15 enforces edge-to-edge. Dark system icons keep the light surface legible.
        int systemBarFlags = View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR;
        if (Build.VERSION.SDK_INT >= 27) systemBarFlags |= View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR;
        else getWindow().setNavigationBarColor(INK);
        getWindow().getDecorView().setSystemUiVisibility(systemBarFlags);
        modelsAvailable = LiveModels.available(getAssets());
        tiny = getPreferences(MODE_PRIVATE).getBoolean("tiny", false);
        setContentView(buildScreen());
    }

    @Override protected void onStart() {
        super.onStart();
        IntentFilter filter = new IntentFilter(RecordingForegroundService.ACTION_LIVE_STATE);
        ContextCompat.registerReceiver(this, receiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED);
        handler.post(clock);
    }

    @Override protected void onStop() {
        handler.removeCallbacks(clock);
        unregisterReceiver(receiver);
        super.onStop();
    }

    private View buildScreen() {
        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(PAPER);
        scroll.setFillViewport(true);
        LinearLayout content = column();
        content.setGravity(Gravity.CENTER_HORIZONTAL);
        scroll.addView(content);
        content.setOnApplyWindowInsetsListener((view, insets) -> {
            content.setPadding(dp(22) + insets.getSystemWindowInsetLeft(),
                    dp(10) + insets.getSystemWindowInsetTop(),
                    dp(22) + insets.getSystemWindowInsetRight(),
                    dp(20) + insets.getSystemWindowInsetBottom());
            return insets;
        });
        LinearLayout root = column();
        content.addView(root, new LinearLayout.LayoutParams(-1, -2));
        root.addOnLayoutChangeListener((v, l, t, r, b, ol, ot, or, ob) -> {
            int width = Math.min(content.getWidth() - content.getPaddingLeft() - content.getPaddingRight(), dp(480));
            if (width > 0 && root.getLayoutParams().width != width) {
                root.getLayoutParams().width = width;
                root.requestLayout();
            }
        });
        Button back = button("‹  Research Logger", v -> finish());
        style(back, PAPER, MUTED);
        add(root, back, 0);
        back.setGravity(Gravity.START | Gravity.CENTER_VERTICAL);
        TextView title = label("Heart rate", 34, INK, true);
        add(root, title, 4);
        TextView eyebrow = label("GALAXY WATCH  /  LIVE PPG", 11, RED, true);
        eyebrow.setLetterSpacing(.10f);
        add(root, eyebrow, 4);

        LinearLayout card = column();
        card.setBackground(surface(WHITE, 26));
        card.setPadding(dp(20), dp(20), dp(20), dp(20));
        add(root, card, 18);
        status = label("Ready to start", 14, MUTED, true);
        card.addView(status);
        LinearLayout value = new LinearLayout(this);
        value.setGravity(Gravity.START | Gravity.CENTER_VERTICAL);
        reading = label("—", 84, INK, true);
        reading.setIncludeFontPadding(false);
        reading.setTypeface(Typeface.create("sans-serif-light", Typeface.NORMAL));
        reading.setLetterSpacing(-.06f);
        value.addView(reading);
        TextView unit = label("BPM", 15, RED, true);
        unit.setPadding(dp(12), dp(30), 0, 0);
        value.addView(unit);
        add(card, value, 2);
        detail = label("", 13, MUTED, false);
        add(card, detail, 4);
        progress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progress.setMax(30);
        progress.setProgressTintList(ColorStateList.valueOf(RED));
        progress.setProgressBackgroundTintList(ColorStateList.valueOf(LINE));
        LinearLayout.LayoutParams loading = new LinearLayout.LayoutParams(-1, dp(4));
        loading.topMargin = dp(12);
        card.addView(progress, loading);
        trend = new Trend();
        LinearLayout.LayoutParams chart = new LinearLayout.LayoutParams(-1, dp(76));
        chart.topMargin = dp(12);
        card.addView(trend, chart);
        TextView chartLabel = label("LAST 90 SEC", 10, MUTED, true);
        chartLabel.setLetterSpacing(.1f);
        add(card, chartLabel, 4);

        LinearLayout modes = new LinearLayout(this);
        modes.setBackground(surface(LINE, 18));
        modes.setPadding(dp(4), dp(4), dp(4), dp(4));
        fullMode = button("CNN", v -> select(false));
        tinyMode = button("TinyPPG + CNN", v -> select(true));
        modes.addView(fullMode, new LinearLayout.LayoutParams(0, -2, 1));
        modes.addView(tinyMode, new LinearLayout.LayoutParams(0, -2, 1));
        add(root, modes, 18);
        startStop = button("Start", v -> toggle());
        style(startStop, INK, WHITE);
        startStop.setMinHeight(dp(56));
        add(root, startStop, 12);
        TextView footer = label("On-device research estimate", 12, MUTED, false);
        footer.setGravity(Gravity.CENTER);
        add(root, footer, 12);
        return scroll;
    }

    private void toggle() {
        LiveMonitor.State state = RecordingForegroundService.liveState();
        if (state != null && state.active()) {
            send(RecordingForegroundService.ACTION_LIVE_STOP);
        } else if (Build.VERSION.SDK_INT >= 31 && checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.BLUETOOTH_CONNECT}, PERMISSION_REQUEST);
        } else {
            trend.clear();
            send(RecordingForegroundService.ACTION_LIVE_START);
        }
    }

    @Override public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (request != PERMISSION_REQUEST) return;
        if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
            send(RecordingForegroundService.ACTION_LIVE_START);
        } else {
            localError = "Allow nearby devices to connect";
            render();
        }
    }

    private void select(boolean useTiny) {
        if (tiny == useTiny) return;
        tiny = useTiny;
        trend.clear();
        getPreferences(MODE_PRIVATE).edit().putBoolean("tiny", tiny).apply();
        LiveMonitor.State state = RecordingForegroundService.liveState();
        if (requesting || (state != null && state.active())) send(RecordingForegroundService.ACTION_LIVE_MODE);
        else render();
    }

    private void send(String action) {
        localError = null;
        requesting = true;
        try {
            startService(RecordingForegroundService.command(this, action)
                    .putExtra(RecordingForegroundService.EXTRA_TINY, tiny));
        } catch (IllegalStateException | SecurityException e) {
            localError = "Open the app and try again";
            requesting = false;
        }
        if (requesting) startStop.setEnabled(false);
        handler.postDelayed(() -> {
            requesting = false;
            if (!isDestroyed()) render();
        }, 700);
    }

    private void render() {
        LiveMonitor.State state = RecordingForegroundService.liveState();
        boolean active = state != null && state.active();
        long now = SystemClock.elapsedRealtime();
        long age = active ? (now - state.measuredAt()) / 1000 : 0;
        boolean show = active && tiny == state.tiny() && Float.isFinite(state.bpm()) && age < 16;
        int buffered = active ? state.bufferedSeconds() : 0;
        status.setText(!modelsAvailable ? "Model files unavailable" : localError != null ? localError
                : state == null ? "Ready to start" : state.status());
        status.setTextColor(show ? RED : MUTED);
        reading.setText(show ? String.valueOf(Math.round(state.bpm())) : "—");
        detail.setText(show ? (age == 0 ? "Updated just now" : "Updated " + age + " s ago")
                : buffered > 0 && buffered < 30 ? buffered + " / 30 s"
                : active ? "" : "30 seconds of PPG for the first estimate");
        progress.setVisibility(active && buffered > 0 && buffered < 30 ? View.VISIBLE : View.INVISIBLE);
        progress.setProgress(buffered);
        if (show) trend.record(state.measuredAt(), state.bpm());
        else trend.breakLine = true;
        trend.invalidate();
        if (fullMode.isSelected() != !tiny || tinyMode.isSelected() != tiny) {
            fullMode.setSelected(!tiny);
            tinyMode.setSelected(tiny);
            style(fullMode, tiny ? LINE : WHITE, tiny ? MUTED : INK);
            style(tinyMode, tiny ? WHITE : LINE, tiny ? INK : MUTED);
        }
        startStop.setEnabled(modelsAvailable && !requesting);
        startStop.setText(active ? "Stop" : "Start");
    }

    private LinearLayout column() {
        LinearLayout view = new LinearLayout(this);
        view.setOrientation(LinearLayout.VERTICAL);
        return view;
    }

    private TextView label(String text, int size, int color, boolean bold) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextSize(size);
        view.setTextColor(color);
        if (bold) view.setTypeface(Typeface.DEFAULT_BOLD);
        return view;
    }

    private Button button(String text, View.OnClickListener click) {
        Button view = new Button(this);
        view.setAllCaps(false);
        view.setText(text);
        view.setTextSize(15);
        view.setMinHeight(dp(48));
        view.setOnClickListener(click);
        view.setStateListAnimator(null);
        return view;
    }

    private void style(Button button, int background, int foreground) {
        button.setTextColor(foreground);
        button.setBackground(new RippleDrawable(ColorStateList.valueOf(0x2024211F),
                surface(background, 14), null));
    }

    private GradientDrawable surface(int color, int radius) {
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(color);
        shape.setCornerRadius(dp(radius));
        return shape;
    }

    private void add(LinearLayout parent, View child, int top) {
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        params.topMargin = dp(top);
        parent.addView(child, params);
    }

    private int dp(int value) { return Math.round(value * getResources().getDisplayMetrics().density); }

    private record Point(long timestamp, float bpm, boolean connect) {}

    private final class Trend extends View {
        private static final long SPAN = 90_000;
        private final ArrayDeque<Point> points = new ArrayDeque<>();
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private boolean breakLine;

        Trend() { super(LiveHeartRateActivity.this); }

        void record(long at, float bpm) {
            if (points.isEmpty() || at > points.getLast().timestamp()) {
                points.addLast(new Point(at, bpm, !breakLine));
                breakLine = false;
            }
        }

        void clear() { points.clear(); }

        @Override protected void onDraw(Canvas canvas) {
            long start = SystemClock.elapsedRealtime() - SPAN;
            while (!points.isEmpty() && points.getFirst().timestamp() < start) points.removeFirst();
            float center = getHeight() / 2f;
            paint.setColor(LINE);
            paint.setStrokeWidth(dp(1));
            for (int i = 1; i < 4; i++) canvas.drawLine(0, i * center / 2, getWidth(), i * center / 2, paint);
            if (points.isEmpty()) return;
            float low = points.getFirst().bpm() - 5;
            float high = low + 10;
            for (Point p : points) {
                low = Math.min(low, p.bpm());
                high = Math.max(high, p.bpm());
            }
            paint.setColor(RED);
            paint.setStrokeWidth(dp(2));
            paint.setStrokeCap(Paint.Cap.ROUND);
            Point prior = null;
            float px = 0, py = 0;
            for (Point p : points) {
                float x = Math.min(getWidth() - dp(3), (p.timestamp() - start) * getWidth() / (float) SPAN);
                float y = getHeight() - dp(6) - (p.bpm() - low) / (high - low) * (getHeight() - dp(12));
                if (prior != null && p.connect() && p.timestamp() - prior.timestamp() < 16_000) canvas.drawLine(px, py, x, y, paint);
                else canvas.drawCircle(x, y, dp(3), paint);
                prior = p;
                px = x;
                py = y;
            }
        }
    }
}
