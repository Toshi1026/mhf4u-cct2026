"""地球（Blender）のテクスチャを焼く → exports/v3/blender/earth/tex_*.png

  ../../venv/bin/python blender/prep_earth.py

  tex_base.png   ：Natural Earth I（陰影つき）の陸を、空中写真に近い暗めの緑・茶へ寄せたもの（10800×5400、正距円筒）。
  tex_baseland.png：Natural Earth 50m の陸マスク（同じ大きさ）。海は Blender の海の色。
  tex_<名前>.png ：地理院の空中写真のモザイク（Web メルカトル）。アルファ＝陸（標高の欠測でない所）を 1.5px ぼかしたもの。
  tex_<名前>_sea.png：写真の海を使う重み（海岸から 0〜8km はうすく写真の海の色＝濁り・浅い所が見える、沖は 0）。
"""
import json
import os

import cv2
import numpy as np
import shapefile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
E = os.path.join(ROOT, 'exports', 'v3', 'blender', 'earth')
NE = os.path.join(ROOT, 'tools', 'models', 'ne')


REF = {}


def land_stats(bgr, m):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    v = lab[m > 0]
    return v.mean(0), v.std(0) + 1e-3


def match(bgr, m, ref, k=1.0):
    """陸の色（Lab の平均・ばらつき）を基準（四国 z10 の陸）へ寄せる。k：寄せる強さ。"""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    mu, sd = land_stats(bgr, m)
    t = (lab - mu) / sd * (sd + (ref[1] - sd) * k) + (mu + (ref[0] - mu) * k)
    return cv2.cvtColor(np.clip(t, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def ref_stats():
    if not REF:
        img = cv2.imread(os.path.join(E, 'mosaic_shikoku.png'), cv2.IMREAD_UNCHANGED)
        land = cv2.imread(os.path.join(E, 'land_shikoku.png'), 0)
        REF['s'] = land_stats(img[..., :3], (land > 0) & (img[..., 3] > 0))
    return REF['s']


def base():
    W, H = 10800, 5400
    sf = shapefile.Reader(os.path.join(NE, 'ne_50m_land', 'ne_50m_land.shp'))
    m = np.zeros((H, W), np.uint8)
    for sh in sf.shapes():
        pts = np.array(sh.points)
        parts = list(sh.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            p = pts[a:b]
            xy = np.stack([(p[:, 0] + 180) / 360 * W, (90 - p[:, 1]) / 180 * H], 1)
            cv2.fillPoly(m, [np.round(xy * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
    cv2.imwrite(os.path.join(E, 'tex_baseland.png'), m)
    a = cv2.imread(os.path.join(E, 'earth_ne1.jpg')).astype(np.float32) / 255
    # パステルの地図色 → 空中写真に近い色（暗く・緑と茶を濃く）
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.6 + 0.08, 0, 1)
    hsv[..., 2] = np.clip(hsv[..., 2] ** 1.8 * 0.62, 0, 1)
    b = np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) * 255, 0, 255).astype(np.uint8)
    b = match(b, m > 127, ref_stats(), 0.8)
    cv2.imwrite(os.path.join(E, 'tex_base.png'), b)


def mosaic(name):
    meta = json.load(open(os.path.join(E, 'mosaic_%s.json' % name)))
    img = cv2.imread(os.path.join(E, 'mosaic_%s.png' % name), cv2.IMREAD_UNCHANGED)
    land = cv2.imread(os.path.join(E, 'land_%s.png' % name), 0)
    have = img[..., 3] > 0
    la = cv2.GaussianBlur(land.astype(np.float32) / 255, (0, 0), 1.5) * have
    out = img.copy()
    if name != 'shikoku':
        out[..., :3] = match(img[..., :3], (land > 0) & have, ref_stats(), 0.9)
    out[..., 3] = np.clip(la * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(E, 'tex_%s.png' % name), out)
    # 海岸からの距離（km）：1px の km はタイルの z と緯度 33.5° から
    km_px = 40075.0 * np.cos(np.radians(33.5)) / (256 * 2 ** meta['z'])
    d = cv2.distanceTransform((land == 0).astype(np.uint8), cv2.DIST_L2, 5) * km_px
    sea = np.exp(-d / 6.0) * (land == 0) * have
    cv2.imwrite(os.path.join(E, 'tex_%s_sea.png' % name), np.clip(sea * 255, 0, 255).astype(np.uint8))
    # 日本のまわり 25km（国土地理院の陸がある所の近く）：Natural Earth の粗い陸を消して、この陸マスクだけを使う
    r = max(1, int(round(25.0 / km_px)))
    near = cv2.dilate((land > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    near = cv2.GaussianBlur(near.astype(np.float32), (0, 0), r / 3.0)
    cv2.imwrite(os.path.join(E, 'tex_%s_near.png' % name), np.clip(near, 0, 255).astype(np.uint8))
    print(name, img.shape, 'km/px %.3f' % km_px)


if __name__ == '__main__':
    import sys
    if '--no-base' not in sys.argv:
        base()
    for n in ('japan', 'shikoku', 'tosa'):
        mosaic(n)
