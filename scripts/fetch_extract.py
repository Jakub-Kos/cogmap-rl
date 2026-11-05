"""Download the local OSM extract (BBBike Copenhagen, ~50 MB) into data/extracts/ and verify its checksum.

Used instead of the public Overpass API, which is frequently overloaded.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request

from cogmap.env.osm_local import EXTRACT_URLS, EXTRACTS, extract_path

UA = {"User-Agent": "cogmap-rl-student-project"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="copenhagen")
    ap.add_argument("--force", action="store_true", help="download again even if the file exists")
    a = ap.parse_args()
    dest = extract_path(a.city)
    EXTRACTS.mkdir(parents=True, exist_ok=True)
    url = EXTRACT_URLS[a.city]
    if dest.exists() and not a.force:
        print(f"{dest} already exists (use --force to refresh)")
        return
    print(f"downloading {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r, open(dest, "wb") as f:
        f.write(r.read())
    md5 = hashlib.md5(dest.read_bytes()).hexdigest()
    sums_url = url.rsplit("/", 1)[0] + "/CHECKSUM.txt"
    sums = urllib.request.urlopen(urllib.request.Request(sums_url, headers=UA)).read().decode()
    ok = any(md5 in line and dest.name in line for line in sums.splitlines())
    print(f"{dest.name}: {dest.stat().st_size / 1e6:.1f} MB, md5 {md5} -> checksum {'OK' if ok else 'NOT FOUND in CHECKSUM.txt'}")


if __name__ == "__main__":
    main()
