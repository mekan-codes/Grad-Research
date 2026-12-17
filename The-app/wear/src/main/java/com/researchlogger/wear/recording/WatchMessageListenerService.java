package com.researchlogger.wear.recording;

import android.content.Intent;
import android.os.Build;

import com.google.android.gms.wearable.DataEvent;
import com.google.android.gms.wearable.DataEventBuffer;
import com.google.android.gms.wearable.DataMapItem;
import com.google.android.gms.wearable.MessageEvent;
import com.google.android.gms.wearable.WearableListenerService;
import com.researchlogger.wear.protocol.WearProtocol;

import org.json.JSONObject;

import java.nio.charset.StandardCharsets;

public final class WatchMessageListenerService extends WearableListenerService {
    @Override
    public void onMessageReceived(MessageEvent event) {
        if (WearProtocol.LIVE_START.equals(event.getPath()) || WearProtocol.LIVE_STOP.equals(event.getPath())) {
            boolean starting = WearProtocol.LIVE_START.equals(event.getPath());
            String session = new String(event.getData(), StandardCharsets.UTF_8);
            if (!session.matches("[0-9a-f-]{36}")) return;
            Intent intent = WatchRecordingService.command(this, starting
                    ? WatchRecordingService.ACTION_LIVE_START : WatchRecordingService.ACTION_LIVE_STOP)
                    .putExtra(WatchRecordingService.EXTRA_SESSION_ID, session)
                    .putExtra(WatchRecordingService.EXTRA_PHONE_NODE, event.getSourceNodeId());
            try {
                if (starting && !WatchRecordingService.isRunning()) startForegroundService(intent);
                else startService(intent);
            } catch (IllegalStateException | SecurityException e) {
                com.google.android.gms.wearable.Wearable.getMessageClient(this).sendMessage(
                        event.getSourceNodeId(), WearProtocol.LIVE_ERROR,
                        (session + "\nOpen Research Logger on the watch").getBytes(StandardCharsets.UTF_8));
            }
        } else if (WearProtocol.START_SESSION.equals(event.getPath())) {
            startWatch(new String(event.getData(), StandardCharsets.UTF_8));
        } else if (WearProtocol.STOP_SESSION.equals(event.getPath())) {
            startService(WatchRecordingService.command(this, WatchRecordingService.ACTION_STOP));
        } else if (WearProtocol.WATCH_STATUS_COMMAND.equals(event.getPath())) {
            startService(WatchRecordingService.command(this, WatchRecordingService.ACTION_STATUS));
        } else if (WearProtocol.WATCH_FILE_ACK.equals(event.getPath())) {
            acknowledge(new String(event.getData(), StandardCharsets.UTF_8));
        } else if (WearProtocol.PHONE_STATE.equals(event.getPath())) {
            String state = new String(event.getData(), StandardCharsets.UTF_8);
            com.researchlogger.wear.ui.ProtocolState.receive(this, state);
            Intent intent = new Intent(WatchRecordingService.ACTION_PHONE_STATE);
            intent.setPackage(getPackageName());
            intent.putExtra(WatchRecordingService.EXTRA_STATE_JSON,
                    state);
            sendBroadcast(intent);
        }
    }

    @Override
    public void onDataChanged(DataEventBuffer events) {
        for (DataEvent event : events) {
            if (event.getType() != DataEvent.TYPE_CHANGED) continue;
            String path = event.getDataItem().getUri().getPath();
            if (WearProtocol.CONTROL.equals(path)) {
                com.google.android.gms.wearable.DataMap map =
                        DataMapItem.fromDataItem(event.getDataItem()).getDataMap();
                String action = map.getString("action", "");
                String payload = map.getString("payload", "");
                if ("start".equals(action)) startWatch(payload);
                if ("stop".equals(action)) {
                    startService(WatchRecordingService.command(this, WatchRecordingService.ACTION_STOP));
                }
            } else if (path != null && path.startsWith(WearProtocol.WATCH_FILE_ACK_PREFIX)) {
                com.google.android.gms.wearable.DataMap map =
                        DataMapItem.fromDataItem(event.getDataItem()).getDataMap();
                acknowledge(map.getString("session_id", "") + "|" + map.getString("file_name", ""));
            }
        }
    }

    private void startWatch(String payload) {
        Intent intent = WatchRecordingService.command(this, WatchRecordingService.ACTION_START);
        try {
            JSONObject json = new JSONObject(payload);
            intent.putExtra(WatchRecordingService.EXTRA_SESSION_ID, json.optString("session_id"));
            intent.putExtra(WatchRecordingService.EXTRA_START_EPOCH_NS,
                    json.optLong("session_start_epoch_ns", System.currentTimeMillis() * 1_000_000L));
        } catch (Exception ignored) {
            intent.putExtra(WatchRecordingService.EXTRA_START_EPOCH_NS,
                    System.currentTimeMillis() * 1_000_000L);
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(intent);
        } else {
            startService(intent);
        }
    }

    private void acknowledge(String payload) {
        String[] parts = payload.split("\\|", 2);
        if (parts.length == 2) {
            WatchSessionWriter.deleteAcknowledged(this, parts[0], parts[1]);
        }
    }
}
