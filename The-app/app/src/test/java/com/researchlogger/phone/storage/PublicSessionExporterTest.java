package com.researchlogger.phone.storage;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;

public final class PublicSessionExporterTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();

    @Test
    public void selectsCsvAndMetadataWithoutPrivateTransferMarkers() throws Exception {
        File session = temporary.newFolder("session_20260928_120000");
        byte[] ppg = "timestamp_ns,ppg_green\n1,123\n".getBytes(StandardCharsets.UTF_8);
        Files.write(new File(session, "watch_ppg.csv").toPath(), ppg);
        Files.write(new File(session, "metadata.json").toPath(),
                "{\"session_id\":\"test\"}".getBytes(StandardCharsets.UTF_8));
        Files.write(new File(session, ".watch_ppg_received").toPath(), new byte[0]);

        List<File> files = PublicSessionExporter.sessionFiles(session);

        assertEquals(2, files.size());
        assertEquals("metadata.json", files.get(0).getName());
        assertEquals("watch_ppg.csv", files.get(1).getName());
        assertTrue(java.util.Arrays.equals(ppg, Files.readAllBytes(files.get(1).toPath())));
    }
}
