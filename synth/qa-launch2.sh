#!/bin/sh
# qa-launch2.sh <source> <out.jsonl> [total] [rounds] — flock-guarded, <=2 workers.
src=$1 out=$2 total=${3:-2} rounds=${4:-3}
lock=/tmp/qa-synth2.lock
exec 9>$lock
flock -n 9 || { echo 'another qa-synth2 holds the lock'; exit 1; }
n=$(pgrep -fc 'qa-synth2.jl' || true)
[ "$n" -ge 2 ] && { echo "$n workers already live"; exit 1; }
for i in 0 1; do
  nohup ~/.local/bin/jolt run ~/projects/halo/one-shot-bench/qa-synth2.jl "$src" "$out" "$i" "$total" 7889 "$rounds" >$(dirname "$out")/qa2-shard$i.log 2>&1 &
done
echo launched 2 workers total=$total rounds=$rounds
