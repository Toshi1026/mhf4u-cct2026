"""サイネージ カット 6（建物の昼 → 夜）を Blender の光で作るための下ごしらえ（venv の Python）。

  venv/bin/python tools/v3/blender/sg_night_prep.py

これまで（build_sg.DayToNight）は夜の写真を昼の写真へ 6 点で合わせて重ねていた（屋根の線が二重になる・看板が白く飛ぶ）。
ここでは昼の写真（曇り＝影が少ない＝色の元にそのまま使える）だけを使い、夜の写真は「どこが光るか」の手本にする。
出力（exports/v3/blender/sg/night/）：
  tex_day.png（2800×1867）・depth.npy（同じ大きさの視差）・sky.png（空の重み）・sign.png（看板の板）・halo.png（看板の
  うしろの壁に回る光）・windows.png（灯る 2 つの窓）・lights.json（軒の電球・軒下の灯り・ローソンの入口の光の位置）
座標は 2800 幅の写真の px。夜の写真（写真 12）で光っている所を、昼の写真の上で拾い直したもの。
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'signage'))
import build_sg as SG  # noqa: E402

OUT = os.path.join(ROOT, 'exports', 'v3', 'blender', 'sg', 'night')
WW = 2800

SIGN_BOX = (1070, 650, 1575, 1145)          # 看板（文字の弧・魚・円盤）を囲む箱
WINDOWS = [(1388, 1256, 1460, 1334), (1552, 1260, 1622, 1336)]      # 夜に灯る窓（3 つ目・4 つ目）
APEX, EAVE_L, EAVE_R = (1320, 428), (478, 806), (2280, 904)        # 屋根の線（頂点・左の端・右の端）
BULB_A, BULB_B, BULB_DX = (290, 1562), (2500, 1626), 110            # 軒の電球の列（左端・右端・間隔）
ENTRANCE = (1560, 1700)                     # 軒の下の入口（ローソン）の光の中心


def main():
    os.makedirs(OUT, exist_ok=True)
    im = ImageOps.exif_transpose(Image.open(SG.PHOTO_DAY)).convert('RGB')
    s = WW / im.width
    im = im.resize((WW, round(im.height * s)), Image.LANCZOS)
    im.save(os.path.join(OUT, 'tex_day.png'))
    a = np.asarray(im).astype(np.float32) / 255
    h, w = a.shape[:2]
    # 奥行き（sg_prep と同じモデル）
    dp = os.path.join(OUT, 'depth.npy')
    if not os.path.exists(dp):
        import sg_prep
        np.save(dp, sg_prep.depth(im))
    d = np.load(dp)
    dn = (d - np.percentile(d, 1)) / (np.percentile(d, 99) - np.percentile(d, 1))
    # 空：遠い（視差が小さい）＋明るい＋色が薄い。電線・電柱は空にしない（夕方に影絵で残る）
    L = a.mean(2)
    sat = a.max(2) - a.min(2)
    far = cv2.dilate((dn < 0.12).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
    sky = far * np.clip((L - 0.62) / 0.08, 0, 1) * np.clip((0.16 - sat) / 0.06, 0, 1)
    sky = cv2.GaussianBlur(sky, (0, 0), 1.2)
    cv2.imwrite(os.path.join(OUT, 'sky.png'), (sky * 65535).astype(np.uint16))
    # 看板の板：箱の中の、壁（明るい灰色）より暗い所
    x0, y0, x1, y1 = SIGN_BOX
    sign = np.zeros((h, w), np.float32)
    box = L[y0:y1, x0:x1]
    sign[y0:y1, x0:x1] = np.clip((0.52 - box) / 0.10, 0, 1)
    sign[:720, :1180] = 0                    # 箱の上の角に入る屋根の垂木（暗い）を外す
    sign[:720, 1460:] = 0
    sign = cv2.morphologyEx(sign, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cv2.imwrite(os.path.join(OUT, 'sign.png'), (sign * 65535).astype(np.uint16))
    # 看板のうしろから壁に回る光（バックライトの看板）：板の縁のすぐ外が明るく、離れるほど弱い
    sb = (sign > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(1 - sb, cv2.DIST_L2, 5)
    halo = np.exp(-dist / 9.0) * (1 - sign) + 0.35 * np.exp(-dist / 40.0) * (1 - sign)
    halo = cv2.GaussianBlur(halo.astype(np.float32), (0, 0), 1.5)
    cv2.imwrite(os.path.join(OUT, 'halo.png'), (np.clip(halo, 0, 1) * 65535).astype(np.uint16))
    win = np.zeros((h, w), np.float32)
    for (a0, b0, a1, b1) in WINDOWS:
        win[b0 + 6:b1 - 6, a0 + 6:a1 - 6] = 1
    win = cv2.GaussianBlur(win, (0, 0), 1.0)
    cv2.imwrite(os.path.join(OUT, 'windows.png'), (win * 65535).astype(np.uint16))
    bulbs = []
    n = int((BULB_B[0] - BULB_A[0]) / BULB_DX) + 1
    for i in range(n):
        x = BULB_A[0] + i * BULB_DX
        y = BULB_A[1] + (x - BULB_A[0]) * (BULB_B[1] - BULB_A[1]) / (BULB_B[0] - BULB_A[0])
        bulbs.append([x, y])
    eaves = []
    for end in (EAVE_L, EAVE_R):
        for q in np.linspace(0.12, 0.92, 7):
            x = APEX[0] + (end[0] - APEX[0]) * q
            y = APEX[1] + (end[1] - APEX[1]) * q + 70
            eaves.append([x, y])
    json.dump(dict(w=w, h=h, f_px=55.0 / 22.3 * w, bulbs=bulbs, eaves=eaves, entrance=ENTRANCE,
                   sign_box=SIGN_BOX, subj=30.0, far=300.0), open(os.path.join(OUT, 'lights.json'), 'w'), indent=1)
    print(w, h, len(bulbs), 'bulbs')


if __name__ == '__main__':
    main()
