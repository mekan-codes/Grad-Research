package com.researchlogger.phone.wear;

import android.content.Context;
import android.util.Log;

import com.google.android.gms.tasks.Tasks;
import com.google.android.gms.wearable.Node;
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

    public void shutdown() {
        executor.shutdownNow();
    }
}
