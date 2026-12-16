# C// Playground for Android

An Android app that edits and runs C// programs on the phone. It contains the whole
`c2c` front end (lexer, parser, type checker, formatter, standard library) and the
built-in [interpreter](cli.md#interpreter), compiled from this crate into
`libc2c.so`; no C++ compiler or network access is needed.

Features: code editor with C// syntax colors, a row of symbol keys (`{ } ( ) [ ] ; ...`)
for phone keyboards, ▶ Run / ■ Stop, Format (`c2c fmt`), the bundled examples
(`hello`, `god_mode`, `lang_tour`, `tensor_ops`, `stdlib_tour`, `gpu_saxpy`), compile and runtime
errors with source snippets, and the program is kept between sessions.

## Install

1. Open the repository's **Actions** tab → workflow **Android APK** → the latest green run
   → download the artifact **c2-playground-apk** (a zip with `c2-playground.apk`). When a
   GitHub Release is published, the workflow also attaches the APK to it.
2. Copy the APK to the phone and open it (allow "install unknown apps" for your browser
   or file manager). Android 8.0 or newer; arm64, armv7 and x86_64 devices.

The APK is signed with a debug key, so Android may warn that it comes from an unknown
developer. To publish on a store, sign a release build with your own key.

## Limits

The app runs programs with the interpreter, so results equal `c2c run`, but scalar loops
are much slower than native code, `parallel for` and GPU kernels run sequentially, and
`extern "C"` is limited to `strlen`, `abs`, `labs`, `llabs` and C math functions.
`save`/`load` paths under `/tmp/` go to the app's cache directory. Programs can import
`std/...` and the bundled `lib/geometry.c2`.

## Build it yourself

```bash
rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
export ANDROID_HOME=~/Android/Sdk ANDROID_NDK_HOME=~/Android/Sdk/ndk/<version>
scripts/build_android.sh            # → target/c2-playground.apk (needs gradle 8.7+, JDK 17)
scripts/android_smoke_test.sh       # with an emulator or device connected (adb)
```

How it fits together:

| Part | Where |
|---|---|
| JNI entry points (`run`, `cancel`, `format`, `examples`, `version`), no JNI crate | `src/jni.rs` |
| Interpreter | `src/interp/` |
| App (Java, no extra libraries): editor, highlighter, console | `android/app/src/main/java/dev/c2lang/app/` |
| Build and smoke test | `scripts/build_android.sh`, `scripts/android_smoke_test.sh` |
| CI (APK artifact, emulator test, release upload) | `.github/workflows/android.yml` |
