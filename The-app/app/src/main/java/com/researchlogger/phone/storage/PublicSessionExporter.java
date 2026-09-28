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

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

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
        String zipName = session.getName() + ".zip";
        File temporary = File.createTempFile("research_session_", ".zip", context.getCacheDir());
        try {
            try (OutputStream output = new FileOutputStream(temporary)) {
                writeZip(session, output);
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                publishWithMediaStore(context, temporary, zipName);
            } else {
                publishLegacy(context, temporary, zipName);
            }
            return DISPLAY_FOLDER + "/" + zipName;
        } finally {
            if (!temporary.delete()) temporary.deleteOnExit();
        }
    }

    /** Package-visible for a plain JVM test of the files placed in each archive. */
    static int writeZip(File session, OutputStream destination) throws IOException {
        int added = 0;
        try (ZipOutputStream zip = new ZipOutputStream(destination)) {
            byte[] buffer = new byte[64 * 1024];
            for (String name : SESSION_FILES) {
                File source = new File(session, name);
                if (!source.isFile()) continue;
                zip.putNextEntry(new ZipEntry(name));
                try (InputStream input = new FileInputStream(source)) {
                    int count;
                    while ((count = input.read(buffer)) != -1) zip.write(buffer, 0, count);
                }
                zip.closeEntry();
                added++;
            }
        }
        if (added == 0) throw new IOException("Session has no recording files: " + session);
        return added;
    }

    private static void publishWithMediaStore(Context context, File archive, String name)
            throws IOException {
        ContentResolver resolver = context.getContentResolver();
        Uri collection = MediaStore.Downloads.EXTERNAL_CONTENT_URI;
        Uri target = findExisting(resolver, collection, name);
        boolean created = target == null;
        if (created) {
            ContentValues values = new ContentValues();
            values.put(MediaStore.MediaColumns.DISPLAY_NAME, name);
            values.put(MediaStore.MediaColumns.MIME_TYPE, "application/zip");
            values.put(MediaStore.MediaColumns.RELATIVE_PATH, RELATIVE_FOLDER);
            values.put(MediaStore.MediaColumns.IS_PENDING, 1);
            target = resolver.insert(collection, values);
            if (target == null) throw new IOException("Could not create public session archive");
        }
        try {
            try (InputStream input = new FileInputStream(archive);
                 OutputStream output = resolver.openOutputStream(target, created ? "w" : "rwt")) {
                if (output == null) throw new IOException("Could not write public session archive");
                byte[] buffer = new byte[64 * 1024];
                int count;
                while ((count = input.read(buffer)) != -1) output.write(buffer, 0, count);
            }
            if (created) {
                ContentValues visible = new ContentValues();
                visible.put(MediaStore.MediaColumns.IS_PENDING, 0);
                if (resolver.update(target, visible, null, null) != 1) {
                    throw new IOException("Could not publish session archive");
                }
            }
        } catch (Exception e) {
            if (created) resolver.delete(target, null, null);
            if (e instanceof IOException) throw (IOException) e;
            throw new IOException("Public session export failed", e);
        }
    }

    private static Uri findExisting(ContentResolver resolver, Uri collection, String name) {
        String[] columns = {MediaStore.MediaColumns._ID};
        String selection = MediaStore.MediaColumns.DISPLAY_NAME + "=? AND "
                + MediaStore.MediaColumns.RELATIVE_PATH + "=?";
        try (Cursor cursor = resolver.query(collection, columns, selection,
                new String[]{name, RELATIVE_FOLDER}, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                return ContentUris.withAppendedId(collection, cursor.getLong(0));
            }
        }
        return null;
    }

    @SuppressWarnings("deprecation")
    private static void publishLegacy(Context context, File archive, String name) throws IOException {
        if (context.checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE)
                != PackageManager.PERMISSION_GRANTED) {
            throw new IOException("Storage permission is required on Android 9 or older");
        }
        File folder = new File(Environment.getExternalStoragePublicDirectory(
                Environment.DIRECTORY_DOWNLOADS), "ResearchLogger");
        if (!folder.isDirectory() && !folder.mkdirs()) {
            throw new IOException("Could not create " + folder);
        }
        try (InputStream input = new FileInputStream(archive);
             OutputStream output = new FileOutputStream(new File(folder, name), false)) {
            byte[] buffer = new byte[64 * 1024];
            int count;
            while ((count = input.read(buffer)) != -1) output.write(buffer, 0, count);
        }
    }

    private PublicSessionExporter() {
    }
}
