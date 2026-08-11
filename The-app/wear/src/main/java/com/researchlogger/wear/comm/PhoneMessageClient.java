package com.researchlogger.wear.comm;

import android.content.Context;
import android.util.Log;

import com.google.android.gms.tasks.Tasks;
import com.google.android.gms.wearable.Node;
import com.google.android.gms.wearable.Wearable;

import org.json.JSONObject;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class PhoneMessageClient {
    private static final String TAG = "ResearchLoggerWatch";

    private final Context context;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();

    public PhoneMessageClient(Context context) {
        this.context = context.getApplicationContext();
    }

    public void send(String path, String payload) {
        byte[] data = payload == null ? new byte[0] : payload.getBytes(StandardCharsets.UTF_8);
        executor.execute(() -> {
            try {
                List<Node> nodes = Tasks.await(Wearable.getNodeClient(context).getConnectedNodes());
                for (Node node : nodes) {
                    Tasks.await(Wearable.getMessageClient(context).sendMessage(node.getId(), path, data));
                }
            } catch (Exception e) {
                Log.e(TAG, "Phone message failed: " + path, e);
            }
        });
    }

    public void sendStatus(String path, String message, boolean recording, long ppgCount, long imuCount) {
        try {
            JSONObject json = new JSONObject();
            json.put("message", message);
            json.put("recording", recording);
            json.put("ppg_samples", ppgCount);
            json.put("imu_samples", imuCount);
            json.put("watch_model", android.os.Build.MANUFACTURER + " " + android.os.Build.MODEL);
            send(path, json.toString());
        } catch (Exception e) {
            send(path, message);
        }
    }

    public void shutdown() {
        executor.shutdownNow();
    }
}
