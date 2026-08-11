package com.researchlogger.wear.recording;

import android.content.Intent;
import android.os.Build;

import com.google.android.gms.wearable.MessageEvent;
import com.google.android.gms.wearable.WearableListenerService;
import com.researchlogger.wear.protocol.WearProtocol;

public final class WatchMessageListenerService extends WearableListenerService {
    @Override
    public void onMessageReceived(MessageEvent event) {
        if (WearProtocol.START_SESSION.equals(event.getPath())) {
            Intent intent = WatchRecordingService.command(this, WatchRecordingService.ACTION_START);
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                startForegroundService(intent);
            } else {
                startService(intent);
            }
        } else if (WearProtocol.STOP_SESSION.equals(event.getPath())) {
            startService(WatchRecordingService.command(this, WatchRecordingService.ACTION_STOP));
        } else if (WearProtocol.WATCH_STATUS_COMMAND.equals(event.getPath())) {
            startService(WatchRecordingService.command(this, WatchRecordingService.ACTION_STATUS));
        }
    }
}
