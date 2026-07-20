r"""
Geotag PotPlayer frame-grabs with the location + time of their source GoPro
video.

PotPlayer saves captures as  <VIDEO>.MP4_<grabDate>_<grabTime>.jpg  — the date
in the name is when the screenshot was taken (playback), NOT the moment in the
flight and NOT a video position. So we can't recover the exact GPS point; we
tag each frame with:
  * TIME     = the video's real recording time  (GoPro:CreationDate, local)
  * LOCATION = median GPS position of that video (the drop-zone / flight area)

Requires the SD card in the slot (videos read from E:\DCIM\100GOPRO) and
exiftool on PATH. Run:  python geotag_potplayer.py [photo_dir]
"""
import os
import re
import sys
import glob
import subprocess
import statistics

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpstrack

PHOTO_DIR = sys.argv[1] if len(sys.argv) > 1 else r"D:\potplayer"
VID_DIRS = [r"E:\DCIM\100GOPRO"]


def _exif(*args):
    return subprocess.run(["exiftool", *args], capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def find_video(vid):
    for d in VID_DIRS:
        m = glob.glob(os.path.join(d, vid + "*.MP4"))
        if m:
            return m[0]
    return None


def video_time(path):
    for tag in ("-CreationDate", "-CreateDate", "-FileModifyDate"):
        t = _exif("-s3", "-d", "%Y:%m:%d %H:%M:%S", tag, path).stdout.strip()
        if t:
            return t
    return None


def video_gps(path):
    try:
        s = gpstrack.parse_gpmf(gpstrack.extract_gpmd(path))
    except Exception:
        return None
    fx = [x for x in s if x["fix"] >= 2 and -300 < x["alt"] < 12000]
    if not fx:
        return None
    return (statistics.median(x["lat"] for x in fx),
            statistics.median(x["lon"] for x in fx),
            statistics.median(x["alt"] for x in fx))


def main():
    photos = sorted(glob.glob(os.path.join(PHOTO_DIR, "*.jpg")) +
                    glob.glob(os.path.join(PHOTO_DIR, "*.png")))
    groups = {}
    for p in photos:
        m = re.match(r"(GX\d+)", os.path.basename(p))
        groups.setdefault(m.group(1) if m else "?", []).append(p)

    tagged = skipped = 0
    meta = {}
    for vid, ps in sorted(groups.items()):
        if not re.fullmatch(r"GX\d+", vid):
            print(f"  {vid}: not a GoPro frame -> skipped {len(ps)} photos")
            skipped += len(ps)
            continue
        if vid not in meta:
            v = find_video(vid)
            meta[vid] = None if not v else dict(
                name=os.path.basename(v), time=video_time(v), gps=video_gps(v))
        m = meta[vid]
        if m is None:
            print(f"  {vid}: SOURCE VIDEO NOT ON CARD -> skipped {len(ps)} photos")
            skipped += len(ps)
            continue

        args = ["-overwrite_original", "-P"]
        if m["time"]:
            args += [f"-DateTimeOriginal={m['time']}",
                     f"-CreateDate={m['time']}", f"-ModifyDate={m['time']}"]
        if m["gps"]:
            lat, lon, alt = m["gps"]
            args += [f"-GPSLatitudeRef={'N' if lat >= 0 else 'S'}",
                     f"-GPSLatitude={abs(lat)}",
                     f"-GPSLongitudeRef={'E' if lon >= 0 else 'W'}",
                     f"-GPSLongitude={abs(lon)}",
                     f"-GPSAltitudeRef={0 if alt >= 0 else 1}",
                     f"-GPSAltitude={abs(alt)}"]
        r = _exif(*args, *ps)
        ok = "1 image files updated" in r.stdout or f"{len(ps)} image files updated" in r.stdout
        gtxt = f"{m['gps'][0]:.5f},{m['gps'][1]:.5f}" if m["gps"] else "NO-GPS"
        print(f"  {vid} [{m['name']}]  time={m['time']}  gps={gtxt}  "
              f"-> {len(ps)} photos  {'OK' if ok else r.stdout.strip().splitlines()[-1:]}" )
        tagged += len(ps)

    print(f"\nDone: {tagged} tagged, {skipped} skipped.")


if __name__ == "__main__":
    main()
