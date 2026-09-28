package com.researchlogger.phone.storage;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.HashMap;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

public final class PublicSessionExporterTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();

    @Test
    public void archivesRecordingFilesWithoutPrivateTransferMarkers() throws Exception {
        File session = temporary.newFolder("session_20260928_120000");
        Files.write(new File(session, "watch_ppg.csv").toPath(),
                "timestamp_ns,ppg_green\n1,123\n".getBytes(StandardCharsets.UTF_8));
        Files.write(new File(session, "metadata.json").toPath(),
                "{\"session_id\":\"test\"}".getBytes(StandardCharsets.UTF_8));
        Files.write(new File(session, ".watch_ppg_received").toPath(), new byte[0]);
        ByteArrayOutputStream output = new ByteArrayOutputStream();

        assertEquals(2, PublicSessionExporter.writeZip(session, output));
        Map<String, String> entries = new HashMap<>();
        try (ZipInputStream zip = new ZipInputStream(new ByteArrayInputStream(output.toByteArray()))) {
            ZipEntry entry;
            while ((entry = zip.getNextEntry()) != null) {
                ByteArrayOutputStream contents = new ByteArrayOutputStream();
                byte[] buffer = new byte[4096];
                int count;
                while ((count = zip.read(buffer)) != -1) contents.write(buffer, 0, count);
                entries.put(entry.getName(), new String(contents.toByteArray(), StandardCharsets.UTF_8));
            }
        }
        assertEquals(2, entries.size());
        assertTrue(entries.get("watch_ppg.csv").contains("1,123"));
        assertTrue(entries.get("metadata.json").contains("session_id"));
        assertFalse(entries.containsKey(".watch_ppg_received"));
    }
}
