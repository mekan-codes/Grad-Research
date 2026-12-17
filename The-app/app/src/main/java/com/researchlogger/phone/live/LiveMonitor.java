package com.researchlogger.phone.live;

import android.content.Context;
import android.os.SystemClock;
import android.util.Log;

import com.google.android.gms.tasks.Tasks;
import com.google.android.gms.wearable.Node;
import com.google.android.gms.wearable.Wearable;
import com.researchlogger.phone.wear.WearProtocol;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.TimeUnit;

/** Owned by the recording service's serial worker. The watch lease is renewed only while active. */
public final class LiveMonitor {
    private static final long STALE_MS = 16_000;
    private final Context context;
    private final String session = UUID.randomUUID().toString();
    private final long started = SystemClock.elapsedRealtime();
    private PpgWindow window = new PpgWindow();
    private LiveModels models;
    private String node;
    private String watchError;
    private boolean modelError;
    private boolean tiny;
    private long nextPing;
    private long receivedAt;
    private long attemptedSample;
    private long measuredAt;
    private float bpm = Float.NaN;

    public record State(boolean active, boolean tiny, String status, int bufferedSeconds,
                        float bpm, long measuredAt) {}

    public LiveMonitor(Context context, boolean tiny) {
        this.context = context;
        this.tiny = tiny;
    }

    public State tick() {
        long now = SystemClock.elapsedRealtime();
        if (now >= nextPing) {
            if (node == null) {
                try {
                    List<Node> nodes = Tasks.await(Wearable.getNodeClient(context).getConnectedNodes(),
                            1, TimeUnit.SECONDS);
                    for (Node candidate : nodes) {
                        if (node == null || candidate.isNearby()) node = candidate.getId();
                        if (candidate.isNearby()) break;
                    }
                } catch (Exception e) {
                    Log.d("LiveHeartRate", "Watch discovery unavailable", e);
                }
            }
            if (node != null) send(WearProtocol.LIVE_START);
            nextPing = now + (node == null ? 5_000 : 12_000);
        }
        return state(now);
    }

    public State receive(String source, String path, byte[] data) {
        long now = SystemClock.elapsedRealtime();
        if (!source.equals(node)) return state(now);
        String payload = new String(data, StandardCharsets.UTF_8);
        int header = payload.indexOf('\n');
        if (header < 0 || !session.equals(payload.substring(0, header))) return state(now);
        String body = payload.substring(header + 1);
        if (WearProtocol.LIVE_ERROR.equals(path)) {
            watchError = body;
            return state(now);
        }
        if (receivedAt != 0 && now - receivedAt >= STALE_MS) {
            window = new PpgWindow();
            attemptedSample = 0;
            bpm = Float.NaN;
        }
        boolean advanced = false;
        for (String row : body.split("\n")) {
            int comma = row.indexOf(',');
            if (comma < 0) continue;
            try {
                advanced |= window.add(Long.parseLong(row.substring(0, comma)),
                        Integer.parseInt(row.substring(comma + 1)));
            } catch (NumberFormatException ignored) {
                // A malformed row is missing data and is subject to the normal gap check.
            }
        }
        if (advanced) {
            receivedAt = now;
            watchError = null;
            if (window.secondsBuffered() < 30) bpm = Float.NaN;
            if (window.latest() - attemptedSample >= 2 * PpgWindow.SECOND_NS) estimate();
        }
        return state(now);
    }

    public State setMode(boolean tiny) {
        if (this.tiny != tiny) {
            this.tiny = tiny;
            bpm = Float.NaN;
            modelError = false;
            if (receivedAt > 0 && SystemClock.elapsedRealtime() - receivedAt < STALE_MS) estimate();
        }
        return state(SystemClock.elapsedRealtime());
    }

    private void estimate() {
        attemptedSample = window.latest();
        bpm = Float.NaN;
        if (modelError) return;
        float[] ppg = window.prepare();
        if (ppg == null) return;
        try {
            if (models == null) models = new LiveModels(context.getAssets());
            bpm = models.estimate(ppg, tiny);
            measuredAt = SystemClock.elapsedRealtime();
        } catch (Exception | LinkageError e) {
            modelError = true;
            Log.e("LiveHeartRate", "On-device inference failed", e);
        }
    }

    private State state(long now) {
        String status;
        int seconds = 0;
        float result = Float.NaN;
        if (modelError) status = "Model unavailable";
        else if (watchError != null) status = watchError;
        else if (node == null) status = "Connect your watch";
        else if (receivedAt == 0) status = now - started < 30_000 ? "Starting watch sensor" : "Open the app on your watch";
        else if (now - receivedAt >= STALE_MS) status = "Watch signal interrupted";
        else {
            seconds = window.secondsBuffered();
            result = bpm;
            if (Float.isFinite(bpm)) status = "Watch signal live";
            else if (seconds == 0) status = "Adjust watch fit";
            else if (seconds < 30) status = "Collecting signal";
            else status = tiny ? "No usable segment" : "Signal unavailable";
        }
        return new State(true, tiny, status, seconds, result, measuredAt);
    }

    private void send(String path) {
        Wearable.getMessageClient(context).sendMessage(node, path, session.getBytes(StandardCharsets.UTF_8))
                .addOnFailureListener(e -> Log.d("LiveHeartRate", "Watch message failed: " + path, e));
    }

    public void close() {
        if (node != null) send(WearProtocol.LIVE_STOP);
        if (models != null) models.close();
    }
}
