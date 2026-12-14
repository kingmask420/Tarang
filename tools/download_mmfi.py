"""Download MM-Fi environment zips from the official Google Drive (resumable), with a log file.

    python tools/download_mmfi.py <raw_dir> [E01 E04 ...]
"""
import os
import sys
import time
import urllib.error
import urllib.request

FILES = {"E01": "1ExV3AQeHstQ3Z1VBFOC0z1BDtTD5nZ1B", "E02": "1oIPGmsjDlzQsnTDVzIhYRQq-3BHTxQ8o",
         "E03": "1WjfPToIpi1a0cRYBvIr2yZoq_2jQpPQq", "E04": "1-XTwxO0ymJ1AtI5HsOOjD-XTrIHKPaA1"}
SIZES_GB = {"E01": 20.77, "E02": 19.45, "E03": 17.57, "E04": 19.51}
URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"


def log(msg, fh):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def download(env, raw, lf):
    out = os.path.join(raw, f"{env}.zip")
    part = out + ".part"
    if os.path.exists(out + ".done"):
        log(f"{env}: already complete", lf)
        return True
    for attempt in range(1, 200):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(URL.format(id=FILES[env]), headers={
            "User-Agent": "Mozilla/5.0", **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                ctype = r.headers.get("Content-Type", "")
                if "text/html" in ctype:
                    body = r.read(4000).decode(errors="ignore")
                    if "Quota exceeded" in body or "Too many users" in body:
                        log(f"{env}: Google's daily download limit is active; waiting 30 min and trying again "
                            f"(this clears within 24 h - leave this window open)", lf)
                        time.sleep(1800)
                        continue
                    log(f"{env}: Google returned an unexpected web page: {body[:300]!r}", lf)
                    return False
                if have and r.status != 206:
                    log(f"{env}: server ignored resume, restarting from 0", lf)
                    have = 0
                total = have + int(r.headers.get("Content-Length", "0") or 0)
                mode = "ab" if have else "wb"
                t0, got, last = time.time(), 0, 0
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(4 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        if time.time() - last > 10:
                            last = time.time()
                            done = have + got
                            rate = got / max(time.time() - t0, 1e-3) / 1e6
                            eta = (total - done) / max(rate * 1e6, 1) / 60 if total else 0
                            log(f"{env}: {done / 1e9:6.2f} / {total / 1e9:.2f} GB  {rate:5.1f} MB/s  ~{eta:.0f} min left", lf)
            size = os.path.getsize(part)
            if total and size < total:
                raise IOError(f"connection ended early at {size} of {total} bytes")
            os.replace(part, out)
            open(out + ".done", "w").write("ok")
            log(f"{env}: complete ({size / 1e9:.2f} GB)", lf)
            return True
        except (urllib.error.URLError, IOError, TimeoutError, ConnectionError) as e:
            log(f"{env}: attempt {attempt} interrupted: {e}; retrying in 15 s (resumes)", lf)
            time.sleep(15)
    return False


def main():
    raw = sys.argv[1]
    envs = sys.argv[2:] or ["E01", "E04"]
    os.makedirs(raw, exist_ok=True)
    with open(os.path.join(raw, "download_log.txt"), "a", encoding="utf-8") as lf:
        log(f"start: {envs} -> {raw}", lf)
        ok = all(download(e, raw, lf) for e in envs)
        log("ALL DONE" if ok else "STOPPED - see messages above", lf)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
