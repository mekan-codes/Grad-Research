package com.researchlogger.phone.live;

import android.content.res.AssetManager;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

final class LiveModels {
    private static final float ARTIFACT_THRESHOLD = .99f;
    private static final int MIN_CROP = 300;
    private final OrtEnvironment environment = OrtEnvironment.getEnvironment();
    private final AssetManager assets;
    private OrtSession full;
    private OrtSession detector;
    private OrtSession crop;

    LiveModels(AssetManager assets) {
        this.assets = assets;
    }

    static boolean available(AssetManager assets) {
        try {
            String[] files = assets.list("live_hr");
            return files != null && Arrays.asList(files).containsAll(Arrays.asList("full.onnx", "tiny.onnx", "crop.onnx"));
        } catch (IOException e) {
            return false;
        }
    }

    float estimate(float[] ppg, boolean tiny) throws IOException, OrtException {
        try (OnnxTensor input = tensor(ppg)) {
            if (!tiny) {
                if (full == null) full = open("full");
                return predict(full, Collections.singletonMap("ppg", input));
            }
            if (detector == null) detector = open("tiny");
            try (OrtSession.Result result = detector.run(Collections.singletonMap("ppg", input))) {
                float[] scores = ((float[][]) result.get(0).getValue())[0];
                int start = 0;
                int bestStart = 0;
                int bestLength = 0;
                for (int i = 0; i <= scores.length; i++) {
                    if (i < scores.length && scores[i] <= ARTIFACT_THRESHOLD) continue;
                    if (i - start > bestLength) {
                        bestStart = start;
                        bestLength = i - start;
                    }
                    start = i + 1;
                }
                if (bestLength < MIN_CROP) return Float.NaN;
                if (crop == null) crop = open("crop");
                float[] padded = new float[PpgWindow.SIZE];
                System.arraycopy(ppg, bestStart, padded, 0, bestLength);
                try (OnnxTensor values = tensor(padded);
                     OnnxTensor length = OnnxTensor.createTensor(environment,
                             LongBuffer.wrap(new long[]{bestLength}), new long[]{1})) {
                    Map<String, OnnxTensor> inputs = new HashMap<>();
                    inputs.put("ppg", values);
                    inputs.put("lengths", length);
                    return predict(crop, inputs);
                }
            }
        }
    }

    private float predict(OrtSession session, Map<String, OnnxTensor> inputs) throws OrtException {
        try (OrtSession.Result result = session.run(inputs)) {
            return ((float[]) result.get(0).getValue())[0];
        }
    }

    private OnnxTensor tensor(float[] values) throws OrtException {
        return OnnxTensor.createTensor(environment, FloatBuffer.wrap(values), new long[]{1, PpgWindow.SIZE});
    }

    private OrtSession open(String name) throws IOException, OrtException {
        try (InputStream input = assets.open("live_hr/" + name + ".onnx");
             OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(1);
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int size;
            while ((size = input.read(buffer)) != -1) bytes.write(buffer, 0, size);
            return environment.createSession(bytes.toByteArray(), options);
        }
    }

    void close() {
        for (OrtSession session : new OrtSession[]{full, detector, crop}) {
            if (session == null) continue;
            try {
                session.close();
            } catch (OrtException e) {
                android.util.Log.w("LiveHeartRate", "ONNX session close failed", e);
            }
        }
    }
}
