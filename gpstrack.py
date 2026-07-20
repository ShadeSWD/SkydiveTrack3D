"""
Self-contained GoPro GPS track extractor.

- Reads a GoPro .MP4 directly (no ffmpeg): locates the `gpmd` timed-metadata
  track and concatenates its sample payload.
- Parses the GPMF (KLV) stream: supports GPS9 (HERO11/12/13) and GPS5 (older).
- Returns a list of samples: time (UTC seconds), lat, lon, alt(m), speed2d,
  speed3d, fix, dop.

Everything is pure Python + struct so it packages cleanly into a portable exe.
"""
import struct
import mmap
import datetime as _dt

# ---- element size / struct code per GPMF type char -------------------------
_TYPE = {
    'b': (1, 'b'), 'B': (1, 'B'), 'c': (1, 'c'),
    's': (2, 'h'), 'S': (2, 'H'),
    'l': (4, 'i'), 'L': (4, 'I'), 'f': (4, 'f'), 'F': (4, 'I'),
    'j': (8, 'q'), 'J': (8, 'Q'), 'd': (8, 'd'),
    'U': (1, 'c'),
}


# ---------------------------------------------------------------------------
# MP4 container parsing -> raw gpmd payload bytes
# ---------------------------------------------------------------------------
def _iter_boxes(buf, start, end):
    p = start
    while p + 8 <= end:
        size = struct.unpack('>I', buf[p:p + 4])[0]
        typ = buf[p + 4:p + 8]
        hdr = 8
        if size == 1:
            size = struct.unpack('>Q', buf[p + 8:p + 16])[0]
            hdr = 16
        elif size == 0:
            size = end - p
        yield typ, p + hdr, p + size
        p += size


def _find_box(buf, start, end, path):
    """path: list of 4-byte box types to descend."""
    want = path[0]
    for typ, s, e in _iter_boxes(buf, start, end):
        if typ == want:
            if len(path) == 1:
                return s, e
            r = _find_box(buf, s, e, path[1:])
            if r:
                return r
    return None


def _parse_stbl(buf, s, e):
    """Return (sample_sizes[list], chunk_offsets[list], stsc[list of (first_chunk,spc)])."""
    sizes, offsets, stsc = [], [], []
    for typ, bs, be in _iter_boxes(buf, s, e):
        if typ == b'stsz':
            sample_size = struct.unpack('>I', buf[bs + 4:bs + 8])[0]
            count = struct.unpack('>I', buf[bs + 8:bs + 12])[0]
            if sample_size != 0:
                sizes = [sample_size] * count
            else:
                p = bs + 12
                sizes = list(struct.unpack('>%dI' % count, buf[p:p + 4 * count]))
        elif typ == b'stco':
            count = struct.unpack('>I', buf[bs + 4:bs + 8])[0]
            p = bs + 8
            offsets = list(struct.unpack('>%dI' % count, buf[p:p + 4 * count]))
        elif typ == b'co64':
            count = struct.unpack('>I', buf[bs + 4:bs + 8])[0]
            p = bs + 8
            offsets = list(struct.unpack('>%dQ' % count, buf[p:p + 8 * count]))
        elif typ == b'stsc':
            count = struct.unpack('>I', buf[bs + 4:bs + 8])[0]
            p = bs + 8
            for _ in range(count):
                fc, spc, _sdi = struct.unpack('>III', buf[p:p + 12])
                stsc.append((fc, spc))
                p += 12
    return sizes, offsets, stsc


def extract_gpmd(path):
    """Locate the gpmd trak and return its concatenated payload.

    Uses mmap so multi-GB files never load fully into RAM: box headers are
    read on demand and only the (small) metadata samples are materialised.
    """
    with open(path, 'rb') as f:
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        return _extract_gpmd(buf)
    finally:
        buf.close()


def _extract_gpmd(buf):
    end = len(buf)
    moov = _find_box(buf, 0, end, [b'moov'])
    if not moov:
        raise ValueError('no moov box (not a valid MP4?)')

    gpmd_stbl = None
    for typ, ts, te in _iter_boxes(buf, *moov):
        if typ != b'trak':
            continue
        hdlr = _find_box(buf, ts, te, [b'mdia', b'hdlr'])
        if not hdlr:
            continue
        hs, he = hdlr
        handler = buf[hs + 8:hs + 12]  # handler_type fourcc
        # gpmd track: minf/stbl has a gpmd sample entry; handler is 'meta'
        stbl = _find_box(buf, ts, te, [b'mdia', b'minf', b'stbl'])
        if not stbl:
            continue
        stsd = _find_box(buf, stbl[0], stbl[1], [b'stsd'])
        is_gpmd = False
        if stsd:
            ss, se = stsd
            if b'gpmd' in buf[ss:min(se, ss + 64)]:
                is_gpmd = True
        if handler == b'meta' and is_gpmd:
            gpmd_stbl = stbl
            break

    if not gpmd_stbl:
        raise ValueError('no gpmd metadata track found in this file')

    sizes, offsets, stsc = _parse_stbl(buf, *gpmd_stbl)
    if not sizes or not offsets:
        raise ValueError('gpmd sample table empty')

    # expand stsc -> samples-per-chunk for each chunk
    nchunks = len(offsets)
    spc = [0] * nchunks
    if not stsc:
        stsc = [(1, 1)]
    for i, (fc, s_per) in enumerate(stsc):
        last = stsc[i + 1][0] - 1 if i + 1 < len(stsc) else nchunks
        for c in range(fc, last + 1):
            if 1 <= c <= nchunks:
                spc[c - 1] = s_per

    out = bytearray()
    si = 0
    for c in range(nchunks):
        off = offsets[c]
        for _ in range(spc[c]):
            if si >= len(sizes):
                break
            sz = sizes[si]
            out += buf[off:off + sz]
            off += sz
            si += 1
    return bytes(out)


# ---------------------------------------------------------------------------
# GPMF (KLV) parsing
# ---------------------------------------------------------------------------
def _align4(n):
    return (n + 3) & ~3


def _read_values(data, tchar, size, repeat):
    """Simple (single-type) payload -> list of tuples (one per sample)."""
    esize, code = _TYPE[tchar]
    ncols = size // esize
    fmt = '>' + code * ncols
    out = []
    p = 0
    for _ in range(repeat):
        out.append(struct.unpack(fmt, data[p:p + size]))
        p += size
    return out


def _read_complex(data, typestr, size, repeat):
    """Complex '?' payload defined by a TYPE fourcc string like 'lllllSLSS'."""
    cols = []
    for ch in typestr:
        esize, code = _TYPE[ch]
        cols.append((esize, code))
    out = []
    p = 0
    for _ in range(repeat):
        row = []
        q = p
        for esize, code in cols:
            row.append(struct.unpack('>' + code, data[q:q + esize])[0])
            q += esize
        out.append(tuple(row))
        p += size
    return out


def _walk(data, start, end):
    """Yield (key, tchar, size, repeat, payload_bytes) for each KLV at this level."""
    p = start
    while p + 8 <= end:
        key = data[p:p + 4]
        tchar = chr(data[p + 4])
        size = data[p + 5]
        repeat = struct.unpack('>H', data[p + 6:p + 8])[0]
        p += 8
        length = size * repeat
        payload = data[p:p + length]
        yield key, tchar, size, repeat, payload
        p += _align4(length)


def _gps9_time(days, secs):
    base = _dt.datetime(2000, 1, 1, tzinfo=_dt.timezone.utc)
    return (base + _dt.timedelta(days=days, seconds=secs)).timestamp()


def _gpsu_time(s):
    # 'yymmddhhmmss.sss'
    try:
        txt = s.decode('ascii', 'ignore').strip('\x00 ')
        dt = _dt.datetime.strptime(txt[:6], '%y%m%d').replace(tzinfo=_dt.timezone.utc)
        h = int(txt[6:8]); m = int(txt[8:10]); sec = float(txt[10:])
        dt = dt + _dt.timedelta(hours=h, minutes=m, seconds=sec)
        return dt.timestamp()
    except Exception:
        return None


def parse_gpmf(data):
    """Return list of dicts: t, lat, lon, alt, sp2d, sp3d, fix, dop."""
    samples = []
    for key, tchar, size, repeat, payload in _walk(data, 0, len(data)):
        if key != b'DEVC':
            continue
        # descend into DEVC
        for k2, t2, s2, r2, p2 in _walk(payload, 0, len(payload)):
            if k2 != b'STRM':
                continue
            _parse_strm(p2, samples)
    return samples


def _parse_strm(payload, samples):
    scal = None
    typestr = None
    gpsf = None
    gpsu = None
    gps9 = None
    gps5 = None
    for key, tchar, size, repeat, data in _walk(payload, 0, len(payload)):
        if key == b'SCAL':
            vals = _read_values(data, tchar, size, repeat)
            scal = [v[0] for v in vals]
        elif key == b'TYPE':
            typestr = data.decode('ascii', 'ignore').strip('\x00')
        elif key == b'GPSF':
            gpsf = _read_values(data, tchar, size, repeat)[0][0]
        elif key == b'GPSU':
            gpsu = _gpsu_time(data)
        elif key == b'GPS9':
            gps9 = (data, size, repeat)
        elif key == b'GPS5':
            gps5 = _read_values(data, tchar, size, repeat)

    def sc(vals):
        if not scal:
            return list(vals)
        out = []
        for i, v in enumerate(vals):
            d = scal[i] if i < len(scal) else scal[-1]
            out.append(v / d if d else v)
        return out

    if gps9 is not None and typestr:
        data, size, repeat = gps9
        rows = _read_complex(data, typestr, size, repeat)
        for r in rows:
            v = sc(r)
            lat, lon, alt, sp2d, sp3d = v[0], v[1], v[2], v[3], v[4]
            days, secs, dop, fix = v[5], v[6], v[7], v[8]
            t = _gps9_time(days, secs)
            samples.append(dict(t=t, lat=lat, lon=lon, alt=alt,
                                sp2d=sp2d, sp3d=sp3d, fix=int(round(fix)), dop=dop))
    elif gps5 is not None:
        n = len(gps5)
        for i, r in enumerate(gps5):
            v = sc(r)
            lat, lon, alt, sp2d, sp3d = v[0], v[1], v[2], v[3], v[4]
            t = gpsu + (i / n) if (gpsu and n) else None
            samples.append(dict(t=t, lat=lat, lon=lon, alt=alt,
                                sp2d=sp2d, sp3d=sp3d,
                                fix=int(gpsf) if gpsf is not None else 3, dop=None))


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1].endswith('.bin'):
        with open(sys.argv[1], 'rb') as f:
            data = f.read()
        s = parse_gpmf(data)
    else:
        data = extract_gpmd(sys.argv[1])
        print('gpmd payload bytes:', len(data))
        s = parse_gpmf(data)
    print('samples:', len(s))
    if s:
        fixed = [x for x in s if x['fix'] >= 2]
        print('fixed samples:', len(fixed))
        a = fixed or s
        print('first:', a[0])
        print('last :', a[-1])
        alts = [x['alt'] for x in a]
        print('alt min/max:', round(min(alts), 1), round(max(alts), 1))
        lats = [x['lat'] for x in a]; lons = [x['lon'] for x in a]
        print('lat range:', min(lats), max(lats))
        print('lon range:', min(lons), max(lons))
