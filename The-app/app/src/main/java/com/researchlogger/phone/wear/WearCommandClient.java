package com.researchlogger.phone.wear;

import android.content.Context;
import android.util.Log;

import com.google.android.gms.tasks.Tasks;
import com.google.android.gms.wearable.Node;
import com.google.android.gms.wearable.PutDataMapRequest;
import com.google.android.gms.wearable.Wearable;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class WearCommandClient {
    private static final String TAG = "ResearchLoggerWear";

    private final Context context;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();

    public WearCommandClient(Context context) {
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
                Log.i(TAG, "Sent " + path + " to " + nodes.size() + " watch nodes");
            } catch (Exception e) {
                Log.e(TAG, "Wear command failed: " + path, e);
            }
        });
    }

    /** Sends both an immediate message and a durable DataItem control command. */
    public void sendControl(String action, String payload) {
        send("start".equals(action) ? WearProtocol.START_SESSION : WearProtocol.STOP_SESSION, payload);
        executor.execute(() -> {
            try {
                PutDataMapRequest request = PutDataMapRequest.create(WearProtocol.CONTROL);
                request.getDataMap().putString("action", action);
                request.getDataMap().putString("payload", payload == null ? "" : payload);
                request.getDataMap().putLong("nonce", System.currentTimeMillis());
                Tasks.await(Wearable.getDataClient(context).putDataItem(
                        request.asPutDataRequest().setUrgent()));
            } catch (Exception e) {
                Log.e(TAG, "Durable watch control failed: " + action, e);
            }
        });
    }

    public void shutdown() {
        executor.shutdownNow();
    }
}
