package com.researchlogger.protocol;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.view.Gravity;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.TextView;

/** Shared visual language, with a compact layout sized for a round watch. */
public final class ProtocolPanel extends LinearLayout {
    public static final int INK = Color.rgb(12, 22, 26);
    public static final int CARD = Color.rgb(23, 39, 44);
    public static final int WHITE = Color.rgb(242, 245, 235);
    public static final int MUTED = Color.rgb(170, 190, 189);
    public static final int MINT = Color.rgb(177, 232, 193);
    public static final int ORANGE = Color.rgb(255, 183, 130);
    private final TextView eyebrow, title, instruction, next;
    private final Dial dial;
    private final boolean compact;
    private int lastStage = -2;

    public ProtocolPanel(Context context, boolean compact) {
        super(context);
        this.compact = compact;
        setOrientation(VERTICAL);
        setPadding(dp(compact ? 0 : 22), dp(compact ? 0 : 22), dp(compact ? 0 : 22), dp(compact ? 0 : 22));
        if (!compact) setBackground(surface(CARD, 26));
        eyebrow = label("30 MIN / GUIDED RECORDING", compact ? 10 : 12, MINT, true);
        title = label("Ready to record", compact ? 23 : 34, WHITE, true);
        dial = new Dial(context);
        instruction = label("Six activities. Five minutes each.", compact ? 12 : 16, MUTED, false);
        next = label("Starts with seated rest", compact ? 11 : 13, ORANGE, false);
        addView(eyebrow); addView(title);
        addView(dial, new LayoutParams(LayoutParams.MATCH_PARENT, dp(compact ? 87 : 140)));
        addView(instruction); addView(next);
        setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
    }

    public void render(boolean recording, boolean stopping, long elapsedMs, boolean hasSession) {
        int stage = ProtocolPlan.stage(elapsedMs);
        boolean finished = hasSession && !recording;
        int displayStage = !recording && !hasSession ? -1 : stage;
        eyebrow.setText(stopping ? "SAVING SESSION" : finished ? "SESSION SAVED" : recording
                ? stage >= 6 ? "30 / 30 MIN COMPLETE" : String.format(java.util.Locale.US, "ACTIVITY %02d / 06  ·  %d–%d MIN", stage + 1, stage * 5, (stage + 1) * 5)
                : "30 MIN / GUIDED RECORDING");
        String heading = stopping ? "Saving recording" : finished ? "Session finished" : displayStage < 0 ? "Ready to record" : ProtocolPlan.title(stage);
        if (!heading.contentEquals(title.getText())) title.setText(heading);
        instruction.setText(stopping ? "Keep both devices connected while files transfer."
                : finished ? "Your recording is available in saved sessions."
                : displayStage < 0 ? "Six activities. Five minutes each." : ProtocolPlan.instruction(stage));
        next.setText(stopping ? "Finishing watch file transfer" : finished ? "Recorded  " + ProtocolPlan.clock(elapsedMs)
                : displayStage < 0 ? "Starts with seated rest"
                : stage < 5 ? "Next  /  " + ProtocolPlan.title(stage + 1)
                : stage == 5 ? "Next  /  Protocol complete" : "Recording continues until you press Stop");
        dial.remaining = recording && stage < 6 ? ProtocolPlan.remaining(elapsedMs) : displayStage < 0 ? ProtocolPlan.STAGE_MS : 0;
        dial.caption = stopping ? "SAVING" : finished ? "RECORDED" : stage >= 6 ? "COMPLETE" : "LEFT IN ACTIVITY";
        dial.time = finished ? ProtocolPlan.clock(elapsedMs) : ProtocolPlan.clock(dial.remaining);
        dial.setContentDescription(dial.time + " " + dial.caption.toLowerCase(java.util.Locale.US));
        dial.postInvalidateOnAnimation();
        if (recording && stage != lastStage && lastStage >= 0) announceForAccessibility(heading + ". " + ProtocolPlan.instruction(stage));
        lastStage = displayStage;
    }

    private TextView label(String value, int size, int color, boolean bold) {
        TextView text = new TextView(getContext());
        text.setText(value); text.setTextSize(size); text.setTextColor(color);
        text.setGravity(compact ? Gravity.CENTER : Gravity.START);
        text.setPadding(0, dp(4), 0, dp(4));
        text.setTypeface(Typeface.create(bold ? "sans-serif-medium" : "sans-serif", bold ? Typeface.BOLD : Typeface.NORMAL));
        return text;
    }
    public static GradientDrawable surface(int color, int radius) {
        GradientDrawable bg = new GradientDrawable(); bg.setColor(color); bg.setCornerRadius(radius); return bg;
    }
    private int dp(int value) { return Math.round(value * getResources().getDisplayMetrics().density); }

    private final class Dial extends View {
        final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        long remaining = ProtocolPlan.STAGE_MS;
        String time = "05:00", caption = "LEFT IN ACTIVITY";
        Dial(Context context) {
            super(context);
            // A software layer avoids stale display lists on the round Wear OS surface.
            setLayerType(View.LAYER_TYPE_SOFTWARE, null);
        }
        @Override protected void onDraw(Canvas canvas) {
            float density = getResources().getDisplayMetrics().density;
            float cx = compact ? getWidth() / 2f : getHeight() / 2f;
            float cy = getHeight() / 2f;
            float radius = getHeight() / 2f - 7 * density;
            paint.setStyle(Paint.Style.STROKE); paint.setStrokeWidth(4 * density); paint.setColor(Color.rgb(49, 70, 72));
            canvas.drawCircle(cx, cy, radius, paint);
            paint.setColor(MINT); paint.setStrokeCap(Paint.Cap.ROUND);
            canvas.drawArc(cx-radius, cy-radius, cx+radius, cy+radius, -90, 360f * remaining / ProtocolPlan.STAGE_MS, false, paint);
            paint.setStyle(Paint.Style.FILL); paint.setTextAlign(Paint.Align.CENTER); paint.setColor(WHITE);
            paint.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
            paint.setTextSize((compact ? 24 : 30) * getResources().getDisplayMetrics().scaledDensity);
            canvas.drawText(time, cx, cy + 8 * density, paint);
            if (!compact) {
                paint.setTextAlign(Paint.Align.LEFT); paint.setColor(MUTED);
                paint.setTextSize(11 * getResources().getDisplayMetrics().scaledDensity);
                canvas.drawText(caption, cx + radius + 20 * density, cy, paint);
                paint.setColor(ORANGE);
                canvas.drawText("Auto markers", cx + radius + 20 * density, cy + 22 * density, paint);
            }
        }
    }
}
