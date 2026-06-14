#!/usr/bin/env bash
set -e
B=${REPO_ROOT:-$(pwd)}
cd "$B/baseline_diffab/data"
echo "[postdl] waiting for aria2 to finish..."
for i in $(seq 1 120); do
  grep -q "ARIA_EXIT_0" "$B/aria2.log" 2>/dev/null && { echo "[postdl] aria2 done"; break; }
  if grep -qE "ARIA_EXIT_[1-9]" "$B/aria2.log" 2>/dev/null; then echo "[postdl] aria2 FAILED"; exit 1; fi
  sleep 10
done
echo "[postdl] zip size: $(ls -la all_structures.zip | awk '{print $5}')"
echo "[postdl] testing zip integrity (first/last)..."
unzip -t all_structures.zip >/tmp/unziptest.log 2>&1 && echo "[postdl] zip OK" || { echo "[postdl] zip CORRUPT"; tail -3 /tmp/unziptest.log; exit 2; }
echo "[postdl] extracting..."
unzip -q -o all_structures.zip
echo "[postdl] chothia pdbs: $(ls all_structures/chothia 2>/dev/null | wc -l)"
rm -f all_structures.zip
df -h ${REPO_ROOT:-$(pwd)} | tail -1
echo "POSTDL_DONE"
