#!/bin/bash
# Download BasinATLAS v10 (geodatabase, 2.51 GB zip, official HydroSHEDS
# figshare file 20082137) to data/hydroatlas/, unzip, delete the zip.
set -eu
source "$(dirname "$0")/_env.sh"
mkdir -p data/hydroatlas
python3 - <<'PY'
import os, shutil, sys, time, urllib.request, zipfile
zip_path = "data/hydroatlas/BasinATLAS_Data_v10.gdb.zip"
urls = [
    "https://api.figshare.com/v2/file/download/20082137",
    "https://figshare.com/ndownloader/files/20082137",
]
headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", "Accept": "*/*"}
ok = False
for url in urls:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                print(url, "->", r.status, r.geturl()[:100], r.headers.get("Content-Length"), flush=True)
                if r.status != 200:
                    time.sleep(15); continue
                with open(zip_path + ".part", "wb") as f:
                    shutil.copyfileobj(r, f, length=16 << 20)
            size = os.path.getsize(zip_path + ".part")
            print("downloaded bytes", size, flush=True)
            if size > 2_000_000_000:
                os.rename(zip_path + ".part", zip_path); ok = True; break
        except Exception as e:
            print(url, "error", repr(e), flush=True)
        time.sleep(15)
    if ok:
        break
if not ok:
    sys.exit("download failed")
with zipfile.ZipFile(zip_path) as z:
    z.extractall("data/hydroatlas")
os.remove(zip_path)
import fiona
for root, dirs, _ in os.walk("data/hydroatlas"):
    for d in dirs:
        if d.endswith(".gdb"):
            print("gdb:", os.path.join(root, d), fiona.listlayers(os.path.join(root, d)))
PY
du -sh data/hydroatlas
