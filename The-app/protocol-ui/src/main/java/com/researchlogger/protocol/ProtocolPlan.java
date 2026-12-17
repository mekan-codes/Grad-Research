package com.researchlogger.protocol;

/** The prescribed activity is a timed annotation, not an inferred sensor classification. */
public final class ProtocolPlan {
    public static final long STAGE_MS = 5 * 60_000L;
    public static final int COUNT = 6;
    public static final long TOTAL_MS = COUNT * STAGE_MS;
    private static final String[] MARKERS = {
            "REST_1", "WRIST_MOTION", "TYPING", "WALK", "BRISK_WALK", "RECOVERY"
    };
    private static final String[] TITLES = {
            "Seated rest", "Wrist motion", "Typing / writing", "Normal walking", "Brisk walking", "Seated recovery"
    };
    private static final String[] INSTRUCTIONS = {
            "Sit quietly with your watch arm supported.",
            "Repeat wrist rotation and flexion.",
            "Type or write by hand at your usual pace.",
            "Walk indoors at your normal pace.",
            "Walk briskly along the same route.",
            "Sit down, rest and keep your watch arm still."
    };

    public static int stage(long elapsedMs) {
        return (int) Math.min(COUNT, Math.max(0L, elapsedMs) / STAGE_MS);
    }

    public static String marker(int stage) { return MARKERS[stage]; }
    public static String title(int stage) { return stage >= COUNT ? "Protocol complete" : TITLES[stage]; }
    public static String instruction(int stage) {
        return stage >= COUNT ? "30 minutes complete. Stop when you are ready; recording continues." : INSTRUCTIONS[stage];
    }
    public static long remaining(long elapsedMs) {
        return stage(elapsedMs) >= COUNT ? 0L : STAGE_MS - Math.max(0L, elapsedMs) % STAGE_MS;
    }
    public static String clock(long ms) {
        long seconds = (Math.max(0L, ms) + 999L) / 1000L;
        return String.format(java.util.Locale.US, "%02d:%02d", seconds / 60, seconds % 60);
    }
    private ProtocolPlan() {}
}
