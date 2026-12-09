"""ショット C（03 の最後の引き〜04）と D（05）の材料を、Blender の場面づくり用に書き出す → exports/v3/blender/crater/

  tools/v3 で ../../venv/bin/python blender/export_crater.py

これまでの絵（_shots・_cfx・_crack・c05）と同じ形・同じ時間で Blender に置き直すため、計算済みの値をそのまま渡す：
  geo.npz   ：クレーターの高さ Hm（800²、0.56m）・放出物 ej・碗 bowl・岩 rock、地割れの格子（1367²、0.3m）の到達時刻 A・割れ目 c・
              影の側 dark・めくれた土 s、降ってくるかたまり（P0・V・T0・size・kind・t_land・g・tone・aspect）、
              ゾウ（x・z・y・降り立つフレーム・種類・大きさ）。
  frames.json：絶対フレームごとの shot（C/D）・g（当たってからのフレーム）・カメラ（目・注視点・縦の画角）・
              砂煙の値（衝撃波の前線・転がる輪・ドーム・くすぶる煙）。
座標はこれまでの世界（x 東・y 上・z 南、m）のまま。Blender 側で (x, -z, y) に置きかえる。
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
sys.path.insert(0, V3)
sys.path.insert(0, os.path.join(V3, 'cutC'))
from cutB.beats import _useA  # noqa: E402,F401
import core  # noqa: E402
import timeline_c as TL  # noqa: E402
from cutC.beats import _cfx as CF, _shots as SH, _crack as CK, c03, c04, c05  # noqa: E402

OUT = os.path.join(core.OUT, 'blender', 'crater')


def fov_eff(base_fov, zoom):
    """画面の縦の画角。板は C_OVER 倍の画角・大きさで描いて zoom/C_OVER 倍で画面へ移すので、tan(半分) は C_OVER·tan(base/2)/zoom。"""
    return math.degrees(2 * math.atan(SH.C_OVER * math.tan(math.radians(base_fov) / 2) / zoom))


def main():
    os.makedirs(OUT, exist_ok=True)
    bs = {b['key']: b for b in TL.load()}
    f03, launch, c0, c1 = CF.anchors()
    T3 = c03.timing(bs['03'])
    T4 = c04.timing(bs['04'])
    T5 = c05.timing(bs['05'])
    G1, G2 = CF.crack_times()
    Hm, ej, bowl, GX, GZ, rock = SH.crater()
    A, c, dark, s = CK.maps(G1, G2)
    ch = CF.chunks_C()
    items, Y = c05.layout()
    el = np.array([[it[0], it[1], Y[j], bs['05']['f0'] + c05.land_frame(it[2], T5), it[3], it[4]]
                   for j, it in enumerate(items)], np.float32)
    np.savez_compressed(os.path.join(OUT, 'geo.npz'), Hm=Hm, ej=ej.astype(np.float32), bowl=bowl.astype(np.float32),
                        rock=rock, A=A, c=c, dark=dark, s=s,
                        P0=ch.P0, V=ch.V, T0=ch.T0, size=ch.size, kind=ch.kind, t_land=ch.t_land, tone=ch.tone,
                        aspect=ch.aspect, el=el)
    frames = []
    for key, shot in (('03', 'C'), ('04', 'C'), ('05', 'D')):
        b = bs[key]
        for i in range(b['n']):
            fa = b['f0'] + i
            if fa < c0:
                continue
            g = fa - launch
            if shot == 'C':
                eye, tgt, z = SH.C_EYE, SH.C_TGT, CF.zoom_at(b, i)
            else:
                eye, tgt, z = SH.D_EYE, SH.D_TGT, CF.zoom_D(b, i)
            Rs = CF.sweep_R(g)
            frames.append(dict(
                f=fa, shot=shot, g=g, eye=list(eye), tgt=list(tgt), fov=fov_eff(SH.C_FOV, z), zoom=z,
                sweep=Rs, sweep_a=0.40 * float(np.clip((2900 - Rs) / 500.0, 0, 1)),
                ring=CF.ring_R(g), ring_a=0.78 * math.exp(-max(g - 35, 0) / 95.0),
                dome=CF.dome_R(g), dome_a=0.92 * float(np.clip(1 - (g - 42) / 52.0, 0, 1)) ** 1.4,
                smoke_a=(0.35 if shot == 'D' else 1.0) * float(np.clip((g - 30) / 25.0, 0, 1))))
    meta = dict(launch=launch, c0=c0, c1=c1, G1=G1, G2=G2, hit_abs=f03 + T3['hit'], to04_abs=bs['04']['f0'] + T4['to'],
                to05_abs=bs['05']['f0'] + T5['to'], zo05_abs=bs['05']['f0'] + T5['zo'], drop=c05.DROP, el_len=c05.EL_LEN,
                crater=SH.CR, crack=dict(cell=CK.CELL, ng=CK.NG), sun=list(map(float, CF.SH.F.SUN)) if hasattr(CF.SH, 'F') else None,
                frames=frames)
    json.dump(meta, open(os.path.join(OUT, 'frames.json'), 'w'), indent=1)
    print('frames', frames[0]['f'], '..', frames[-1]['f'], len(frames), 'G1 G2', G1, G2, 'chunks', ch.n, 'elephants', len(el))


if __name__ == '__main__':
    main()
