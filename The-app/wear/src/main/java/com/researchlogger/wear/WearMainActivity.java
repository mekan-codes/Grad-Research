package com.researchlogger.wear;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.ArrayList;

public final class WearMainActivity extends Activity {
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestNeededPermissions();

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(18, 18, 18, 18);
        TextView title = new TextView(this);
        title.setText("Research Logger Watch");
        title.setTextSize(18);
        TextView status = new TextView(this);
        status.setText("Use the phone Start/Stop controls. Watch recording runs in the foreground service.");
        status.setTextSize(14);
        root.addView(title);
        root.addView(status);
        setContentView(root);
    }

    private void requestNeededPermissions() {
        ArrayList<String> permissions = new ArrayList<>();
        addIfMissing(permissions, Manifest.permission.BODY_SENSORS);
        addIfMissing(permissions, Manifest.permission.ACTIVITY_RECOGNITION);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            addIfMissing(permissions, Manifest.permission.POST_NOTIFICATIONS);
        }
        if (!permissions.isEmpty()) {
            requestPermissions(permissions.toArray(new String[0]), 8);
        }
    }

    private void addIfMissing(ArrayList<String> permissions, String permission) {
        if (checkSelfPermission(permission) != PackageManager.PERMISSION_GRANTED) {
            permissions.add(permission);
        }
    }
}
