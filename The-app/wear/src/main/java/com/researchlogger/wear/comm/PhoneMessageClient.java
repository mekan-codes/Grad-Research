package com.researchlogger.wear.comm;

import android.content.Context;
import android.os.ParcelFileDescriptor;
import android.util.Log;

import com.google.android.gms.tasks.Tasks;
import com.google.android.gms.wearable.Asset;
import com.google.android.gms.wearable.Node;
import com.google.android.gms.wearable.PutDataMapRequest;
import com.google.android.gms.wearable.Wearable;

import org.json.JSONObject;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class PhoneMessageClient {
    public interface TransferCallback {
        void onComplete(boolean success, String detail);
    }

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

    public void sendFinalFiles(String sessionId, File ppgFile, File imuFile, TransferCallback callback) {
        executor.execute(() -> {
            boolean ppgQueued = queueFile(sessionId, ppgFile);
            boolean imuQueued = queueFile(sessionId, imuFile);
            boolean success = ppgQueued && imuQueued;
            callback.onComplete(success, success
                    ? "Durable watch files queued for transfer"
                    : "One or more durable watch files could not be queued");
        });
    }

    private boolean queueFile(String sessionId, File file) {
        if (file == null || !file.isFile()) {
            return false;
        }
        ParcelFileDescriptor descriptor = null;
        try {
            descriptor = ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY);
            PutDataMapRequest request = PutDataMapRequest.create(
                    "/researchlogger/watch_file/" + sessionId + "/" + file.getName());
            request.getDataMap().putString("session_id", sessionId);
            request.getDataMap().putString("file_name", file.getName());
            request.getDataMap().putLong("byte_count", file.length());
            request.getDataMap().putLong("nonce", System.currentTimeMillis());
            request.getDataMap().putAsset("file", Asset.createFromFd(descriptor));
            Tasks.await(Wearable.getDataClient(context).putDataItem(
                    request.asPutDataRequest().setUrgent()));
            return true;
        } catch (Exception e) {
            Log.e(TAG, "Watch file queue failed: " + file.getName(), e);
            return false;
        } finally {
            if (descriptor != null) {
                try {
                    descriptor.close();
                } catch (Exception ignored) {
                }
            }
        }
    }

    public void shutdown() {
        executor.shutdownNow();
    }
}
