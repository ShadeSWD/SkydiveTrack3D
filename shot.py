"""Offscreen render: load a GoPro file, draw the 3D scene, save a PNG.
Usage: python shot.py FILE.MP4 out.png [--sat] [--az AZ --el EL]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PyQt5 import QtWidgets, QtCore
import gpstrack, tiles, app as A

def main():
    path = sys.argv[1]
    out = sys.argv[2]
    use_sat = '--sat' in sys.argv
    az = -60.0; el = 20.0
    if '--az' in sys.argv: az = float(sys.argv[sys.argv.index('--az')+1])
    if '--el' in sys.argv: el = float(sys.argv[sys.argv.index('--el')+1])

    qapp = QtWidgets.QApplication(sys.argv)
    v = A.View3D()
    v.resize(1200, 820)
    v.show()
    QtWidgets.QApplication.processEvents()

    s = gpstrack.parse_gpmf(gpstrack.extract_gpmd(path))
    t = A.Track(s)
    v.show_track(t)
    v.setCameraPosition(azimuth=az, elevation=el)
    if use_sat:
        lat=[x['lat'] for x in t.raw]; lon=[x['lon'] for x in t.raw]
        tex,b = tiles.fetch_ground(min(lat),max(lat),min(lon),max(lon))
        v.set_satellite(tex,b,show=True)
    for _ in range(6):
        QtWidgets.QApplication.processEvents()
    img = v.grabFramebuffer()
    img.save(out)
    print("saved", out, img.width(), img.height())
    st = t.stats()
    print("phases:", {A.PHASE_NAME[k]: round(vv['dur']) for k,vv in st['phases'].items()})

if __name__ == '__main__':
    main()
