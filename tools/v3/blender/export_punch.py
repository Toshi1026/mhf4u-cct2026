"""ショット A（03 の頭：草原のパンチ）の材料を Blender 用に書き出す → exports/v3/blender/punch/

  tools/v3 で ../../venv/bin/python blender/export_punch.py

これまでの絵（c03.chunks_A・ks・shock_R・geom）と同じ形・同じ時間のまま渡す（効果音・揺れがかたまりの時間に合っているので変えない）：
  geo.npz   ：かたまり（P0・V・T0・size・kind・t_land・g・tone・aspect・spin）
  frames.json：絶対フレームごとの i・k（launch から）・中の時間 s と、ぶれ用の小さな刻みの s（0.25 フレームごと）・
              衝撃波の半径 Rs・地面の穴の半径 hole・くぼみ（ため）の半径・カメラ（CAM_A）・悪役の距離 d0
座標はこれまでの世界（x 東・y 上・z 南、m）のまま。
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
from cutC.beats import _shots as SH, c03  # noqa: E402

OUT = os.path.join(core.OUT, 'blender', 'punch')


def main():
    os.makedirs(OUT, exist_ok=True)
    bs = {b['key']: b for b in TL.load()}
    b = bs['03']
    T = c03.timing(b)
    f0 = b['f0']
    ch = c03.chunks_A()['ch']
    np.savez_compressed(os.path.join(OUT, 'geo.npz'), P0=ch.P0, V=ch.V, T0=ch.T0, size=ch.size, kind=ch.kind,
                        t_land=ch.t_land, g=np.float64(ch.g), tone=ch.tone, aspect=ch.aspect, spin=ch.spin)
    frames = []
    for i in range(0, T['wb0']):
        k = i - T['launch']
        sub = [round(k + d, 3) for d in (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25)]
        hold_q = (i - T['hit'] + 1) / float(c03.HOLD) if T['hit'] <= i < T['launch'] else (1.0 if i >= T['launch'] else 0.0)
        s = c03.ks(k)
        hole = min(10.0, 1.6 + 2.4 * max(s, 0) ** 0.75) if k >= 0 else 0.0
        frames.append(dict(f=f0 + i, i=i, k=k, s=s, sub=[[x, c03.ks(x)] for x in sub], Rs=c03.shock_R(k),
                           hole=hole, dimple=(1.4 + 0.7 * hold_q) if i >= T['hit'] else 0.0,
                           phase='pre' if i < T['hit'] else ('hold' if i < T['launch'] else 'launch')))
    g = c03.geom()
    meta = dict(f0=f0, hit=f0 + T['hit'], launch=f0 + T['launch'], wu0=f0 + T['wu0'], wb0=f0 + T['wb0'],
                eye=list(SH.CAM_A.eye), tgt=list(SH.CAM_A.target), fov=46.0, d0=g['dist'], focus=SH.FOCUS_A,
                sun=[0.520, 0.588, -0.620], frames=frames)
    json.dump(meta, open(os.path.join(OUT, 'frames.json'), 'w'), indent=1)
    print('punch', len(frames), 'frames', frames[0]['f'], '-', frames[-1]['f'], 'chunks', ch.n, 'd0 %.3f' % g['dist'])


if __name__ == '__main__':
    main()
