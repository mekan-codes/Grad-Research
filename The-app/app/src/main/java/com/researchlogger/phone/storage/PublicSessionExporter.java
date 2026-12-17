package com.researchlogger.phone.storage;

import android.Manifest;
import android.content.ContentResolver;
import android.content.ContentUris;
import android.content.ContentValues;
import android.content.Context;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;
import androidx.annotation.RequiresApi;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;

/** Copies a closed app-specific session into a user-visible Downloads folder. */
public final class PublicSessionExporter {
    public static final String DISPLAY_FOLDER = "Internal storage/Download/ResearchLogger";
    private static final String RELATIVE_FOLDER = Environment.DIRECTORY_DOWNLOADS + "/ResearchLogger/";
    private static final String[] SESSION_FILES = {
            "metadata.json", "events.csv", "watch_ppg.csv", "watch_imu.csv",
            "polar_ecg.csv", "pilot_validation.json", "watch_transfer_error.txt"
    };

    public static File privateSessionsFolder(Context context) throws IOException {
        File documents = context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS);
        if (documents == null) throw new IOException("Phone session storage is unavailable");
        return new File(documents, "sessions");
    }

    public static String exportSession(Context context, File session) throws IOException {
        if (!session.isDirectory() || !session.getName().matches("session_[A-Za-z0-9_.-]+")) {
            throw new IOException("Invalid session folder: " + session);
        }
        List<File> files = sessionFiles(session);
        String relativeFolder = RELATIVE_FOLDER + session.getName() + "/";
        for (File source : files) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                publishWithMediaStore(context, source, relativeFolder);
            } else {
                publishLegacy(context, source, session.getName());
            }
        }
        return DISPLAY_FOLDER + "/" + session.getName();
    }

    /** Keeps private transfer markers and unexpected files out of the public export. */
    static List<File> sessionFiles(File session) throws IOException {
        List<File> files = new ArrayList<>();
        for (String name : SESSION_FILES) {
            File source = new File(session, name);
            if (source.isFile()) files.add(source);
        }
        if (files.isEmpty()) throw new IOException("Session has no recording files: " + session);
        return files;
    }

    @RequiresApi(Build.VERSION_CODES.Q)
    private static void publishWithMediaStore(Context context, File source, String relativeFolder)
            throws IOException {
        ContentResolver resolver = context.getContentResolver();
        Uri collection = MediaStore.Downloads.EXTERNAL_CONTENT_URI;
        Uri target = findExisting(resolver, collection, source.getName(), relativeFolder);
        boolean created = target == null;
        if (created) {
            ContentValues values = new ContentValues();
            values.put(MediaStore.MediaColumns.DISPLAY_NAME, source.getName());
            values.put(MediaStore.MediaColumns.MIME_TYPE, mimeType(source.getName()));
            values.put(MediaStore.MediaColumns.RELATIVE_PATH, relativeFolder);
            values.put(MediaStore.MediaColumns.IS_PENDING, 1);
            target = resolver.insert(collection, values);
            if (target == null) throw new IOException("Could not create public file " + source.getName());
        }
        try {
            try (InputStream input = new FileInputStream(source);
                 OutputStream output = resolver.openOutputStream(target, "rwt")) {
                if (output == null) throw new IOException("Could not write public file " + source.getName());
                copy(input, output);
            }
            if (created) {
                ContentValues visible = new ContentValues();
                visible.put(MediaStore.MediaColumns.IS_PENDING, 0);
                if (resolver.update(target, visible, null, null) != 1) {
                    throw new IOException("Could not publish public file " + source.getName());
                }
            }
        } catch (Exception e) {
            if (created) resolver.delete(target, null, null);
            if (e instanceof IOException) throw (IOException) e;
            throw new IOException("Public file export failed: " + source.getName(), e);
        }
    }

    private static String mimeType(String name) {
        if (name.endsWith(".csv")) return "text/csv";
        if (name.endsWith(".json")) return "application/json";
        return "text/plain";
    }

    private static Uri findExisting(ContentResolver resolver, Uri collection, String name,
                                    String relativeFolder) {
        String[] columns = {MediaStore.MediaColumns._ID};
        String selection = MediaStore.MediaColumns.DISPLAY_NAME + "=? AND "
                + MediaStore.MediaColumns.RELATIVE_PATH + "=?";
        try (Cursor cursor = resolver.query(collection, columns, selection,
                new String[]{name, relativeFolder}, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                return ContentUris.withAppendedId(collection, cursor.getLong(0));
            }
        }
        return null;
    }

    @SuppressWarnings("deprecation")
    private static void publishLegacy(Context context, File source, String sessionId) throws IOException {
        if (context.checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE)
                != PackageManager.PERMISSION_GRANTED) {
            throw new IOException("Storage permission is required on Android 9 or older");
        }
        File folder = new File(Environment.getExternalStoragePublicDirectory(
                Environment.DIRECTORY_DOWNLOADS), "ResearchLogger/" + sessionId);
        if (!folder.isDirectory() && !folder.mkdirs()) {
            throw new IOException("Could not create " + folder);
        }
        try (InputStream input = new FileInputStream(source);
             OutputStream output = new FileOutputStream(new File(folder, source.getName()), false)) {
            copy(input, output);
        }
    }

    private static void copy(InputStream input, OutputStream output) throws IOException {
        byte[] buffer = new byte[64 * 1024];
        int count;
        while ((count = input.read(buffer)) != -1) output.write(buffer, 0, count);
    }

    private PublicSessionExporter() {
    }
}
