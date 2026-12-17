package com.researchlogger.phone;

import android.content.Context;
import android.content.ContextWrapper;
import android.os.SystemClock;
import android.app.NotificationManager;
import com.researchlogger.phone.recording.RecordingForegroundService;
import com.researchlogger.phone.storage.CsvSessionWriter;
import com.researchlogger.protocol.ProtocolPlan;
import java.io.File;
import java.lang.reflect.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;

/** Exercises real annotation code using a detached service and cache-only CSVs, without sensors. */
public final class ProtocolMarkerCheck {
    public static void run(Context context) throws Exception {
        RecordingForegroundService service = new RecordingForegroundService();
        Method attach = ContextWrapper.class.getDeclaredMethod("attachBaseContext", Context.class);
        attach.setAccessible(true); attach.invoke(service, context);
        File cache = new File(context.getCacheDir(), "protocol-marker-check");
        CsvSessionWriter writer = new CsvSessionWriter(context, "session_validation_not_recorded");
        Field folder = CsvSessionWriter.class.getDeclaredField("folder"); folder.setAccessible(true); folder.set(writer, cache);
        long originalStart = CsvSessionWriter.SessionMetadata.sessionStartNs;
        try {
            writer.open();
            long epoch = System.currentTimeMillis() * 1_000_000L;
            CsvSessionWriter.SessionMetadata.sessionStartNs = epoch;
            set(service, "metadata", new CsvSessionWriter.SessionMetadata());
            set(service, "writer", writer); set(service, "recording", true); set(service, "sessionStartNs", epoch);
            Method advance = RecordingForegroundService.class.getDeclaredMethod("advanceProtocol"); advance.setAccessible(true);
            set(service, "protocolStartElapsedMs", SystemClock.elapsedRealtime()); advance.invoke(service);
            set(service, "protocolStartElapsedMs", SystemClock.elapsedRealtime() - 300_000L); advance.invoke(service);
            advance.invoke(service); // Repeated broadcasts must not duplicate activity markers.
            set(service, "protocolStartElapsedMs", SystemClock.elapsedRealtime() - 1_800_000L); advance.invoke(service);
            advance.invoke(service); // Completion is also exactly once.
            List<String> rows = Files.readAllLines(new File(cache, "events.csv").toPath(), StandardCharsets.UTF_8);
            if (rows.size() != 8) throw new AssertionError("Expected exactly seven protocol annotations: " + rows);
            for (int i = 0; i <= 6; i++) {
                String[] values = rows.get(i + 1).split(",");
                String marker = i == 6 ? "PROTOCOL_COMPLETE" : ProtocolPlan.marker(i);
                if (Long.parseLong(values[1]) != i * 300_000L || !marker.equals(values[3]))
                    throw new AssertionError("Incorrect protocol annotation: " + rows.get(i + 1));
            }
        } finally {
            writer.close(); CsvSessionWriter.SessionMetadata.sessionStartNs = originalStart;
            context.getSystemService(NotificationManager.class).cancel(42);
        }
    }
    private static void set(Object target, String name, Object value) throws Exception {
        Field field = target.getClass().getDeclaredField(name); field.setAccessible(true); field.set(target, value);
    }
}
