package com.researchlogger.phone.wear;

import android.content.Intent;
import android.os.Build;
import android.os.Environment;

import com.google.android.gms.wearable.DataEvent;
import com.google.android.gms.wearable.DataEventBuffer;
import com.google.android.gms.wearable.DataMapItem;
import com.google.android.gms.wearable.MessageEvent;
import com.google.android.gms.wearable.PutDataMapRequest;
import com.google.android.gms.wearable.Wearable;
import com.google.android.gms.wearable.WearableListenerService;
import com.researchlogger.phone.recording.RecordingForegroundService;

import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;

public final class PhoneWearListenerService extends WearableListenerService {
    @Override
    public void onMessageReceived(MessageEvent event) {
        if (WearProtocol.LIVE_PPG.equals(event.getPath()) || WearProtocol.LIVE_ERROR.equals(event.getPath())) {
            RecordingForegroundService.receiveLiveMessage(event.getSourceNodeId(), event.getPath(), event.getData());
            return;
        }
        if (WearProtocol.PHONE_COMMAND.equals(event.getPath())) {
            dispatchPhoneCommand(new String(event.getData(), StandardCharsets.UTF_8));
            return;
        }
        RecordingForegroundService.receiveWearMessage(getApplicationContext(), event.getPath(), event.getData());
    }

    /**
     * Routed through the same startService Intent path {@link com.researchlogger.phone.MainActivity} uses,
     * rather than the static receiveWearMessage hook, because that hook is a no-op when the service isn't
     * already running — a watch-initiated Start must work even if the phone app was never opened this boot.
     */
    private void dispatchPhoneCommand(String payload) {
        try {
            JSONObject json = new JSONObject(payload);
            String action = json.optString("action", "");
            Intent intent;
            if ("start".equals(action)) {
                intent = RecordingForegroundService.command(this, RecordingForegroundService.ACTION_START);
            } else if ("stop".equals(action)) {
                intent = RecordingForegroundService.command(this, RecordingForegroundService.ACTION_STOP);
            } else if ("event".equals(action)) {
                intent = RecordingForegroundService.command(this, RecordingForegroundService.ACTION_EVENT)
                        .putExtra(RecordingForegroundService.EXTRA_LABEL, json.optString("label", "Custom"));
            } else if ("validate".equals(action)) {
                intent = RecordingForegroundService.command(this, RecordingForegroundService.ACTION_VALIDATE);
            } else {
                return;
            }
            if ("start".equals(action) && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                startForegroundService(intent);
            } else {
                startService(intent);
            }
        } catch (Exception ignored) {
        }
    }

    @Override
    public void onDataChanged(DataEventBuffer events) {
        for (DataEvent event : events) {
            if (event.getType() != DataEvent.TYPE_CHANGED) continue;
            String path = event.getDataItem().getUri().getPath();
            if (path == null || !path.startsWith(WearProtocol.WATCH_FILE_PREFIX)) continue;
            com.google.android.gms.wearable.DataMap map =
                    DataMapItem.fromDataItem(event.getDataItem()).getDataMap();
            String sessionId = map.getString("session_id", "");
            String fileName = map.getString("file_name", "");
            if (!"watch_ppg.csv".equals(fileName) && !"watch_imu.csv".equals(fileName)) continue;
            com.google.android.gms.wearable.Asset asset = map.getAsset("file");
            if (asset == null || sessionId.isEmpty()) continue;
            Wearable.getDataClient(this).getFdForAsset(asset).addOnSuccessListener(response ->
                    new Thread(() -> installFile(sessionId, fileName, response.getInputStream())).start());
        }
    }

    private void installFile(String sessionId, String fileName, InputStream input) {
        File base = new File(getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS), "sessions");
        File folder = new File(base, sessionId.replaceAll("[^A-Za-z0-9_.-]", "_"));
        File temporary = new File(folder, "." + fileName + ".receiving");
        File target = new File(folder, fileName);
        try {
            if (!folder.exists() && !folder.mkdirs()) throw new IllegalStateException("session folder unavailable");
            try (InputStream source = input; FileOutputStream output = new FileOutputStream(temporary, false)) {
                byte[] buffer = new byte[64 * 1024];
                int read;
                while ((read = source.read(buffer)) >= 0) output.write(buffer, 0, read);
                output.getFD().sync();
            }
            Files.move(temporary.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING);
            new File(folder, "." + fileName.replace(".csv", "_received")).createNewFile();
            RecordingForegroundService.receiveWearFile(getApplicationContext(), sessionId, fileName, target.length());
            acknowledge(sessionId, fileName);
        } catch (Exception e) {
            temporary.delete();
            RecordingForegroundService.receiveWearFileError(
                    getApplicationContext(), sessionId, "Watch file receive failed: " + e.getMessage());
        }
    }

    private void acknowledge(String sessionId, String fileName) {
        byte[] payload = (sessionId + "|" + fileName).getBytes(StandardCharsets.UTF_8);
        Wearable.getNodeClient(this).getConnectedNodes().addOnSuccessListener(nodes -> {
            for (com.google.android.gms.wearable.Node node : nodes) {
                Wearable.getMessageClient(this).sendMessage(
                        node.getId(), WearProtocol.WATCH_FILE_ACK, payload);
            }
        });
        PutDataMapRequest request = PutDataMapRequest.create(
                WearProtocol.WATCH_FILE_ACK_PREFIX + "/" + sessionId + "/" + fileName);
        request.getDataMap().putString("session_id", sessionId);
        request.getDataMap().putString("file_name", fileName);
        request.getDataMap().putLong("nonce", System.currentTimeMillis());
        Wearable.getDataClient(this).putDataItem(request.asPutDataRequest().setUrgent());
    }
}
