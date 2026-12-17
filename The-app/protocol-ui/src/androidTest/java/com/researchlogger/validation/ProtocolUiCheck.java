package com.researchlogger.validation;

import android.app.Activity;
import android.app.Instrumentation;
import android.content.*;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.os.Bundle;
import android.view.*;
import android.widget.TextView;
import com.researchlogger.protocol.ProtocolCue;
import com.researchlogger.protocol.ProtocolPlan;
import java.io.File;
import java.io.FileOutputStream;
import org.json.JSONObject;

/** UI-only preview checks. Never starts sensors or creates a recording session. */
public final class ProtocolUiCheck extends Instrumentation {
    @Override public void onCreate(Bundle arguments) { super.onCreate(arguments); start(); }
    @Override public void onStart() {
        Bundle result = new Bundle();
        Context context = getTargetContext();
        boolean wear = context.getPackageManager().hasSystemFeature(PackageManager.FEATURE_WATCH);
        String activityName = wear ? "com.researchlogger.wear.WearMainActivity" : "com.researchlogger.phone.MainActivity";
        String original = context.getSharedPreferences("protocol_ui", Context.MODE_PRIVATE).getString("state", "{}");
        Activity activity = null;
        int outcome = Activity.RESULT_OK;
        try {
            activity = startActivitySync(new Intent().setClassName(context, activityName).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            waitForIdleSync();
            // Allow the phone's initial connection refresh to finish before preview states.
            Thread.sleep(4000);
            if (!wear) Class.forName("com.researchlogger.phone.ProtocolMarkerCheck").getMethod("run", Context.class).invoke(null, context);
            for (int stage : new int[]{0, 1, 5, 6}) {
                JSONObject state = new JSONObject().put("recording", true).put("stopping", false)
                        .put("session_id", "ui_preview_only").put("protocol_stage", stage)
                        .put("protocol_elapsed_ms", stage * ProtocolPlan.STAGE_MS)
                        .put("collection_status", "UI preview · sensors not started")
                        .put("watch", "UI preview").put("polar", "UI preview");
                Intent preview;
                if (wear) {
                    Class.forName("com.researchlogger.wear.ui.ProtocolState").getMethod("receive", Context.class, String.class).invoke(null, context, state.toString());
                    preview = new Intent("com.researchlogger.watch.PHONE_STATE").putExtra("state_json", state.toString());
                } else {
                    preview = new Intent("com.researchlogger.STATE").putExtra("recording", true).putExtra("stopping", false)
                            .putExtra("session_id", "ui_preview_only").putExtra("protocol_stage", stage)
                            .putExtra("protocol_elapsed_ms", stage * ProtocolPlan.STAGE_MS)
                            .putExtra("watch", "UI preview").putExtra("polar", "UI preview")
                            .putExtra("collection_status", "UI preview · sensors not started");
                    ProtocolCue.vibrate(context);
                }
                context.sendBroadcast(preview.setPackage(context.getPackageName()));
                Thread.sleep(1000); waitForIdleSync();
                Activity current = activity;
                boolean[] found = new boolean[1];
                runOnMainSync(() -> found[0] = contains(current.getWindow().getDecorView(), ProtocolPlan.title(stage)));
                if (!found[0]) throw new AssertionError("Missing activity: " + ProtocolPlan.title(stage));
                Bitmap bitmap = getUiAutomation().takeScreenshot();
                File image = new File(context.getExternalFilesDir(null), "protocol-preview-" + stage + ".png");
                try (FileOutputStream output = new FileOutputStream(image)) { bitmap.compress(Bitmap.CompressFormat.PNG, 100, output); }
            }
            result.putString("result", "PASS: rest, wrist motion, recovery and completion render; transition cues exercised; no sensors started.");
        } catch (Throwable e) {
            result.putString("error", e.toString()); outcome = Activity.RESULT_CANCELED;
        } finally {
            if (wear) context.getSharedPreferences("protocol_ui", Context.MODE_PRIVATE).edit().putString("state", original).remove("cue_stage").remove("cue_session").commit();
        }
        finish(outcome, result);
    }
    private boolean contains(View view, String title) {
        if (view instanceof TextView && title.contentEquals(((TextView) view).getText())) return true;
        if (view instanceof ViewGroup) {
            ViewGroup parent = (ViewGroup) view;
            for (int i = 0; i < parent.getChildCount(); i++) if (contains(parent.getChildAt(i), title)) return true;
        }
        return false;
    }
}
