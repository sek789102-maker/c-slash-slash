#!/usr/bin/env bash
# Builds the C// Playground APK: the c2c crate as libc2c.so for every Android ABI
# (with the NDK's clang as linker), then the Java app with Gradle.
#
# Needs: ANDROID_NDK_HOME, ANDROID_HOME (SDK), `gradle` 8.7+, JDK 17+, and
#   rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
# Output: target/c2-playground.apk (release build, signed with the debug key).
set -euo pipefail
cd "$(dirname "$0")/.."

NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-}}"  # the latter is set on GitHub runners
[ -d "$NDK" ] || { echo "set ANDROID_NDK_HOME to the Android NDK"; exit 1; }
API=26
BIN=$(echo "$NDK"/toolchains/llvm/prebuilt/*/bin)
export CARGO_PROFILE_RELEASE_STRIP=true

for spec in aarch64-linux-android:arm64-v8a:aarch64-linux-android \
            armv7-linux-androideabi:armeabi-v7a:armv7a-linux-androideabi \
            x86_64-linux-android:x86_64:x86_64-linux-android; do
    IFS=: read -r target abi clang <<< "$spec"
    var="CARGO_TARGET_$(echo "$target" | tr 'a-z-' 'A-Z_')_LINKER"
    export "$var=$BIN/${clang}${API}-clang"
    echo "== $target ($abi)"
    cargo rustc --lib --release --target "$target" --crate-type cdylib
    mkdir -p "android/app/src/main/jniLibs/$abi"
    cp "target/$target/release/libc2c.so" "android/app/src/main/jniLibs/$abi/"
done

(cd android && gradle --no-daemon --stacktrace assembleRelease)
cp android/app/build/outputs/apk/release/app-release.apk target/c2-playground.apk
ls -l target/c2-playground.apk
