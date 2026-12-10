"""C08〜C10 の地球（Blender）の地図の材料を集める → exports/v3/blender/earth/

  python3 tools/v3/blender/fetch_earth.py

  ・地球全体：Natural Earth I（50m、陰影つき、パブリックドメイン）tools/models/ne/NE1_50M_SR_W → earth_ne1.jpg（10800×5400 の正距円筒）
  ・日本・四国：国土地理院 地理院タイル「シームレス空中写真」（出典：国土地理院）。Web メルカトルのタイルをつないだ 1 枚と
    その範囲（タイル番号）を mosaic_<名前>.json に。海などタイルがない所は透明（アルファ 0）→ Blender で海の色。
    タイルは tiles/ にためて、2 回目からは取りに行かない。1 枚ずつ順に取る（サーバーに負担をかけない）。
"""
import json
import math
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
OUT = os.path.join(ROOT, 'exports', 'v3', 'blender', 'earth')
URL = 'https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg'
DEM = 'https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png'   # 陸と海の境（標高の欠測＝水）
# 名前：(z, 南, 北, 西, 東)
REGIONS = {
    'japan': (7, 24.0, 46.5, 122.0, 150.0),
    'shikoku': (10, 31.6, 35.2, 131.2, 135.9),
    'tosa': (12, 32.9, 33.9, 132.9, 134.1),
}


def tile_xy(lat, lon, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def get(z, x, y, kind='photo'):
    p = os.path.join(OUT, 'tiles' if kind == 'photo' else 'dem', str(z), str(x), '%d.%s' % (y, 'jpg' if kind == 'photo' else 'png'))
    if os.path.exists(p):
        return p if os.path.getsize(p) > 0 else None
    os.makedirs(os.path.dirname(p), exist_ok=True)
    try:
        req = urllib.request.Request((URL if kind == 'photo' else DEM).format(z=z, x=x, y=y), headers={'User-Agent': 'maze-video-tile-fetch/1.0'})
        with urllib.request.urlopen(req, timeout=30) as r:
            b = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            open(p, 'wb').close()
            return None
        raise
    open(p, 'wb').write(b)
    time.sleep(0.05)
    return p


def mosaic(name, z, s, n, w, e):
    x0, y0 = tile_xy(n, w, z)
    x1, y1 = tile_xy(s, e, z)
    tx0, ty0, tx1, ty1 = int(x0), int(y0), int(x1), int(y1)
    W, H = (tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256
    img = np.zeros((H, W, 4), np.uint8)
    land = np.zeros((H, W), np.uint8)
    got = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            q = get(min(z, 14), tx, ty, 'dem')
            if q is not None:
                d = cv2.imread(q, cv2.IMREAD_COLOR)                  # 欠測（水）は (128, 0, 0) RGB ＝ BGR (0, 0, 128)
                if d is not None:
                    na = (d[..., 2] == 128) & (d[..., 1] == 0) & (d[..., 0] == 0)
                    land[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = np.where(na, 0, 255)
            p = get(z, tx, ty)
            if p is None:
                continue
            t = cv2.imread(p, cv2.IMREAD_COLOR)
            if t is None:
                continue
            img[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256, :3] = t
            img[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256, 3] = 255
            got += 1
        print(name, 'row', ty - ty0 + 1, '/', ty1 - ty0 + 1, flush=True)
    cv2.imwrite(os.path.join(OUT, 'mosaic_%s.png' % name), img)
    cv2.imwrite(os.path.join(OUT, 'land_%s.png' % name), land)
    json.dump(dict(z=z, tx0=tx0, ty0=ty0, tx1=tx1 + 1, ty1=ty1 + 1, w=W, h=H, tiles=got,
                   credit='地理院タイル（シームレス空中写真）国土地理院'), open(os.path.join(OUT, 'mosaic_%s.json' % name), 'w'),
              ensure_ascii=False, indent=1)
    print(name, W, H, 'tiles', got)


def main():
    os.makedirs(OUT, exist_ok=True)
    ne = os.path.join(ROOT, 'tools', 'models', 'ne', 'NE1_50M_SR_W', 'NE1_50M_SR_W', 'NE1_50M_SR_W.tif')
    dst = os.path.join(OUT, 'earth_ne1.jpg')
    if not os.path.exists(dst):
        cv2.imwrite(dst, cv2.imread(ne, cv2.IMREAD_COLOR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    for name in (sys.argv[1:] or REGIONS):
        mosaic(name, *REGIONS[name])


if __name__ == '__main__':
    main()
