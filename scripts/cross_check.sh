#!/usr/bin/env bash
# Cross-platform check: builds every example and regression program for AArch64 Linux
# and x86_64 Windows (MinGW-w64), runs the AArch64 binaries under QEMU and compares
# their output with the expected output.
#
#   sudo apt-get install g++-aarch64-linux-gnu qemu-user g++-mingw-w64-x86-64-posix
#   cargo build && scripts/cross_check.sh
set -u
cd "$(dirname "$0")/.."
C2C=${C2C:-target/debug/c2c}
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
fail=0
check() { # name, actual, expected
    if [ "$2" = "$3" ]; then echo "PASS  $1"; else echo "FAIL  $1"; diff <(echo "$3") <(echo "$2") | head -5; fail=1; fi
}
for f in examples/*.c2 tests/regression/*.c2; do
    n=$(basename "$f" .c2)
    grep -q "^// expect-error:" "$f" && continue
    if command -v x86_64-w64-mingw32-g++-posix >/dev/null; then
        if "$C2C" build --portable --cxx x86_64-w64-mingw32-g++-posix "$f" -o "$OUT/$n.exe" >/dev/null 2>"$OUT/err"; then
            echo "PASS  windows-x64 build $n"
        else
            echo "FAIL  windows-x64 build $n"; head -5 "$OUT/err"; fail=1
        fi
    fi
    command -v aarch64-linux-gnu-g++ >/dev/null || continue
    if ! "$C2C" build --portable --cxx aarch64-linux-gnu-g++ "$f" -o "$OUT/$n" >/dev/null 2>"$OUT/err"; then
        echo "FAIL  aarch64 build $n"; head -5 "$OUT/err"; fail=1; continue
    fi
    if [ -f "tests/expected/$n.out" ]; then
        want=$(cat "tests/expected/$n.out")
    elif grep -q "^// expect:" "$f"; then
        want=$(grep "^// expect:" "$f" | sed 's|^// expect: *||')
    else
        continue   # benchmarks: build only
    fi
    got=$(qemu-aarch64 -L /usr/aarch64-linux-gnu "$OUT/$n" 2>&1)
    check "aarch64 run $n" "$got" "$want"
done
exit $fail
