package com.researchlogger.wear.ui;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import com.researchlogger.protocol.ProtocolCue;
import com.researchlogger.protocol.ProtocolPlan;
import com.researchlogger.wear.WearMainActivity;
import org.json.JSONObject;

/** Receives cues even while the watch recording screen is in the background. */
public final class ProtocolState {
    public static String cached(Context context) {
        return context.getSharedPreferences("protocol_ui", Context.MODE_PRIVATE).getString("state", "{}");
    }
    public static synchronized void receive(Context context, String state) {
        try {
            JSONObject json = new JSONObject(state);
            SharedPreferences preferences = context.getSharedPreferences("protocol_ui", Context.MODE_PRIVATE);
            int stage = json.optInt("protocol_stage", -1);
            String session = json.optString("session_id", "");
            boolean active = json.optBoolean("recording") && !json.optBoolean("stopping");
            boolean changed = stage != preferences.getInt("cue_stage", -1)
                    || !session.equals(preferences.getString("cue_session", ""));
            SharedPreferences.Editor editor = preferences.edit().putString("state", state);
            NotificationManager notifications = context.getSystemService(NotificationManager.class);
            if (active && stage >= 0 && stage <= ProtocolPlan.COUNT && changed) {
                editor.putInt("cue_stage", stage).putString("cue_session", session);
                ProtocolCue.vibrate(context);
                NotificationChannel channel = new NotificationChannel("protocol_activity", "Activity changes", NotificationManager.IMPORTANCE_HIGH);
                channel.enableVibration(false); channel.setSound(null, null);
                notifications.createNotificationChannel(channel);
                PendingIntent open = PendingIntent.getActivity(context, 0,
                        new Intent(context, WearMainActivity.class), PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
                notifications.notify(64, new Notification.Builder(context, "protocol_activity")
                        .setSmallIcon(android.R.drawable.ic_lock_idle_alarm)
                        .setContentTitle(ProtocolPlan.title(stage))
                        .setContentText(ProtocolPlan.instruction(stage))
                        .setStyle(new Notification.BigTextStyle().bigText(ProtocolPlan.instruction(stage)))
                        .setContentIntent(open).setAutoCancel(true).build());
            } else if (!active) notifications.cancel(64);
            editor.apply();
        } catch (Exception ignored) {
        }
    }
    private ProtocolState() {}
}
