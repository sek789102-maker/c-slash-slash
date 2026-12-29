package dev.c2lang.app;

import java.nio.charset.StandardCharsets;

/** The C// interpreter and formatter, compiled from the c2c Rust crate (src/jni.rs). */
final class Native {
    static {
        System.loadLibrary("c2c");
    }

    private Native() {}

    static native byte[] run(byte[] source, byte[] tmpDir);

    static native void cancel();

    /** What the running program has printed so far. */
    static native byte[] output();

    static native byte[] format(byte[] source);

    static native byte[] examples();

    static native byte[] version();

    static String text(byte[] bytes) {
        return new String(bytes, StandardCharsets.UTF_8);
    }

    static byte[] bytes(String s) {
        return s.getBytes(StandardCharsets.UTF_8);
    }

    /** The result of running a program. */
    static final class Result {
        final int exitCode;
        final String stdout;
        final String error;

        Result(int exitCode, String stdout, String error) {
            this.exitCode = exitCode;
            this.stdout = stdout;
            this.error = error;
        }
    }

    /** Decodes "exit\nlen\nstdout error" (lengths in UTF-8 bytes). */
    static Result runProgram(String source, String tmpDir) {
        byte[] raw = run(bytes(source), bytes(tmpDir));
        int a = indexOf(raw, 0);
        int b = indexOf(raw, a + 1);
        int code = Integer.parseInt(new String(raw, 0, a, StandardCharsets.US_ASCII));
        int len = Integer.parseInt(new String(raw, a + 1, b - a - 1, StandardCharsets.US_ASCII));
        String out = new String(raw, b + 1, len, StandardCharsets.UTF_8);
        String err = new String(raw, b + 1 + len, raw.length - b - 1 - len, StandardCharsets.UTF_8);
        return new Result(code, out, err);
    }

    private static int indexOf(byte[] raw, int from) {
        for (int i = from; i < raw.length; i++) {
            if (raw[i] == '\n') return i;
        }
        return raw.length;
    }
}
