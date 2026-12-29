#!/usr/bin/env bash
# Builds every example's generated C++ with sanitizers and runs it several times with
# different thread counts. A crash prints a symbolized stack trace.
#
#   scripts/sanitize.sh [address|thread] [runs]     (default: address 3)
# `address` = AddressSanitizer + UndefinedBehaviorSanitizer.
set -u
cd "$(dirname "$0")/.."
KIND=${1:-address}
RUNS=${2:-3}
C2C=${C2C:-target/debug/c2c}
CXX=${CXX:-$( command -v clang++ >/dev/null && echo clang++ || echo g++ )}
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
case $KIND in
    address) SAN="-fsanitize=address,undefined -fno-sanitize-recover=undefined" ;;
    thread) SAN="-fsanitize=thread" ;;
    *) echo "usage: $0 [address|thread] [runs]"; exit 2 ;;
esac
export ASAN_OPTIONS=detect_leaks=0 TSAN_OPTIONS="halt_on_error=1"
fail=0
for f in examples/*.c2; do
    n=$(basename "$f" .c2)
    # llm_server serves until stopped; tests/server.rs drives it.
    [ "$n" = llm_server ] && continue
    "$C2C" emit --no-line "$f" > "$OUT/$n.cpp" || { fail=1; continue; }
    if ! $CXX -std=c++20 -O1 -g -fno-omit-frame-pointer $SAN -pthread -fopenmp-simd -ffp-contract=fast \
        "$OUT/$n.cpp" -o "$OUT/$n" 2> "$OUT/err"; then
        echo "BUILD FAIL $n"; head -20 "$OUT/err"; fail=1; continue
    fi
    ok=1
    for r in $(seq 1 "$RUNS"); do
        for t in 1 3 8; do
            if ! (cd "$OUT" && C2_THREADS=$t "./$n" > "$OUT/log" 2>&1); then
                echo "FAIL  $n (run $r, C2_THREADS=$t)"
                sed -n '/ERROR\|WARNING: ThreadSanitizer\|runtime error/,$p' "$OUT/log" | grep -v "^  [A-Z].*: *[0-9a-f][0-9a-f]$" | head -80
                fail=1; ok=0; break 2
            fi
        done
    done
    [ $ok = 1 ] && echo "PASS  $n ($KIND, $RUNS runs x threads 1/3/8)"
done
exit $fail
