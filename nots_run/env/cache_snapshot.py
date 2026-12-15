"""Consistent, atomic copy of the APO SQLite response cache (online backup API).
Usage: python cache_snapshot.py SRC DST"""
import os
import sqlite3
import sys
import time

src, dst = sys.argv[1], sys.argv[2]
tmp = dst + ".tmp"
for p in (tmp, tmp + "-journal", tmp + "-wal", tmp + "-shm"):
    if os.path.exists(p):
        os.remove(p)
t0 = time.time()
s = sqlite3.connect(src, timeout=600)
d = sqlite3.connect(tmp)
s.backup(d)
s.close()
d.execute("PRAGMA journal_mode=DELETE")
ok = d.execute("PRAGMA quick_check").fetchone()[0]
n = d.execute("SELECT count(*) FROM calls").fetchone()[0]
d.close()
if ok != "ok":
    sys.exit(f"cache snapshot FAILED quick_check: {ok} (kept old {dst})")
os.replace(tmp, dst)
print(f"cache snapshot {src} -> {dst}: {n} rows, quick_check ok, {time.time() - t0:.1f}s", flush=True)
