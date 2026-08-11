package com.researchlogger.phone.wear;

import com.google.android.gms.wearable.MessageEvent;
import com.google.android.gms.wearable.WearableListenerService;
import com.researchlogger.phone.recording.RecordingForegroundService;

public final class PhoneWearListenerService extends WearableListenerService {
    @Override
    public void onMessageReceived(MessageEvent event) {
        RecordingForegroundService.receiveWearMessage(getApplicationContext(), event.getPath(), event.getData());
    }
}
