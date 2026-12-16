#!/usr/bin/env bash
# Installs target/c2-playground.apk on a running emulator/device, runs the bundled
# hello.c2 inside the app and checks the interpreter's output in logcat.
set -euo pipefail
cd "$(dirname "$0")/.."
adb install -r target/c2-playground.apk
adb logcat -c
adb shell am start -W -n dev.c2lang.app/.MainActivity --ez autorun true
for _ in $(seq 1 60); do
    if adb logcat -d -s C2:I | grep -q "exit "; then break; fi
    sleep 1
done
log=$(adb logcat -d -s C2:I AndroidRuntime:E)
echo "$log"
expected=$(cat tests/expected/hello.out)
if ! grep -q "exit 0" <<< "$log"; then echo "smoke test: the program did not finish with exit 0"; exit 1; fi
while IFS= read -r line; do
    grep -qF -- "$line" <<< "$log" || { echo "smoke test: missing output line: $line"; exit 1; }
done <<< "$expected"
echo "smoke test: OK"
