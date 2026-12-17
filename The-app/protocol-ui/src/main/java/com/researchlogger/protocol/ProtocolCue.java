package com.researchlogger.protocol;

import android.content.Context;
import android.os.VibrationEffect;
import android.os.Vibrator;

/** Called by background services so the cue does not depend on an open activity. */
public final class ProtocolCue {
    public static void vibrate(Context context) {
        Vibrator vibrator = context.getSystemService(Vibrator.class);
        if (vibrator != null && vibrator.hasVibrator()) {
            vibrator.vibrate(VibrationEffect.createWaveform(new long[]{0, 300, 180, 300}, -1));
        }
    }
    private ProtocolCue() {}
}
