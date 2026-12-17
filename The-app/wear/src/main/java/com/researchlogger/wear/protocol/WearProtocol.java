package com.researchlogger.wear.protocol;

public final class WearProtocol {
    private static final String PREFIX = "/researchlogger";

    public static final String START_SESSION = PREFIX + "/start_session";
    public static final String STOP_SESSION = PREFIX + "/stop_session";
    public static final String WATCH_STATUS_COMMAND = PREFIX + "/watch_status_command";
    public static final String WATCH_STATUS = PREFIX + "/watch_status";
    public static final String WATCH_STARTED = PREFIX + "/watch_started";
    public static final String WATCH_PPG_BATCH = PREFIX + "/watch_ppg_batch";
    public static final String LIVE_START = PREFIX + "/live_start";
    public static final String LIVE_STOP = PREFIX + "/live_stop";
    public static final String LIVE_PPG = PREFIX + "/live_ppg";
    public static final String LIVE_ERROR = PREFIX + "/live_error";
    public static final String WATCH_IMU_BATCH = PREFIX + "/watch_imu_batch";
    public static final String WATCH_ERROR = PREFIX + "/watch_error";
    public static final String WATCH_DONE = PREFIX + "/watch_done";
    public static final String CONTROL = PREFIX + "/control";
    public static final String WATCH_FILE_PREFIX = PREFIX + "/watch_file";
    public static final String WATCH_FILE_ACK = PREFIX + "/watch_file_ack";
    public static final String WATCH_FILE_ACK_PREFIX = PREFIX + "/watch_file_ack_item";
    public static final String PHONE_COMMAND = PREFIX + "/phone_command";
    public static final String PHONE_STATE = PREFIX + "/phone_state";

    private WearProtocol() {
    }
}
