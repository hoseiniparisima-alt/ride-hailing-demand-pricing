"""Step 0: download the TLC files into data/raw (skips files that are already there)."""
import urllib.request

from config import RAW, TLC, TRIP_FILES, ZONE_LOOKUP, ZONE_SHAPES


def download_all():
    urls = {name: f"{TLC}/trip-data/{name}" for name in TRIP_FILES.values()}
    urls[ZONE_SHAPES] = f"{TLC}/misc/{ZONE_SHAPES}"
    urls[ZONE_LOOKUP] = f"{TLC}/misc/{ZONE_LOOKUP}"
    for name, url in urls.items():
        target = RAW / name
        if target.exists():
            print(f"have  {name}")
            continue
        print(f"fetch {name}")
        urllib.request.urlretrieve(url, target)


if __name__ == "__main__":
    download_all()
