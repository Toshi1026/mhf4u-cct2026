"""C07 の最後〜C10 のズーム（k ＜ 66）の宇宙のカメラを書き出す → exports/v3/blender/earth/cams.json

  tools/v3 で ../../venv/bin/python blender/export_earth.py

k は C10 の頭からのフレーム（_space）。各 k の絶対フレーム・カメラ（地球の中心が原点の km：C・F・R・U・f・px・py）・
拡大率 zl・狙いの点（着水点）の画面の位置・太陽の向き。Blender 側は km をそのまま 1 単位にする（ECEF、z＝北極）。
"""
import json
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
from cutC.beats import _space as SPC, _globe as GL, c07  # noqa: E402

OUT = os.path.join(core.OUT, 'blender', 'earth')


def main():
    os.makedirs(OUT, exist_ok=True)
    bs = {b['key']: b for b in TL.load()}
    a10 = bs['10']['f0']
    k08, k09 = SPC.offsets()
    k_first = k08 - c07.N_X
    cams = []
    for k in range(k_first, SPC.K_END):
        c = SPC.cam(k)
        cams.append(dict(k=k, f=a10 + k, C=c.C.tolist(), F=c.F.tolist(), R=c.R.tolist(), U=c.U.tolist(), fpx=c.f,
                         px=c.px, py=c.py, zl=SPC.zl_of(k), tgt=SPC.target_screen(k).tolist()))
    json.dump(dict(RE=GL.RE, sun=SPC.sun_dir().tolist(), target_ll=SPC.target_ll(), k08=k08, k09=k09, a10=a10,
                   k_end=SPC.K_END, cams=cams), open(os.path.join(OUT, 'cams.json'), 'w'), indent=1)
    print('k', k_first, '..', SPC.K_END - 1, 'frames', cams[0]['f'], '..', cams[-1]['f'], 'target', SPC.target_ll())


if __name__ == '__main__':
    main()
