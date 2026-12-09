"""完成版の C（exports/v3/master/C_master_v1.mp4）の一部のビートだけを描き直して差し替える → exports/v3/MAZE_v3_ig_C_bl.mp4

  tools/v3 で ../../venv/bin/python blender/splice_c.py 03 04 05 [--preview 6.0-13.5]

  ・指定したビートは、これまでのビートのコード（cutC/beats/cNN.py）で描き直す。Blender の板（_cfx.bl_plate など）があれば
    背景はそれに置きかわり、テロップ・揺れ・グレイン・振りはこれまでどおり上に重なる。
  ・ほかのフレームと音は完成版のまま（音は C_master_audio.wav をそのまま。尺・タイミングは timeline_c と一致を確かめる）。
  ・--preview a-b：その秒の範囲だけを書き出す（確認用）。
白い閃光のチェック：差し替えた所の前後で、平均の明るさの 1 フレームの差が 0.1 を超えたら知らせる。
"""
import importlib
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
sys.path.insert(0, V3)
sys.path.insert(0, os.path.join(V3, 'cutC'))
from cutB.beats import _useA  # noqa: E402,F401
import core  # noqa: E402
import timeline_c as TL  # noqa: E402

MASTER = os.path.join(core.OUT, 'master', 'C_master_v1.mp4')
AUDIO = os.path.join(core.OUT, 'master', 'C_master_audio.wav')
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def master_frames():
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', MASTER, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         stdout=subprocess.PIPE)
    n = core.W * core.H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(core.H, core.W, 3).astype(np.float32) / 255.0
    p.wait()


def main():
    keys = [a for a in sys.argv[1:] if a.isdigit()]
    prev = None
    if '--preview' in sys.argv:
        a, b = sys.argv[sys.argv.index('--preview') + 1].split('-')
        prev = (int(round(float(a) * core.FPS)), int(round(float(b) * core.FPS)))
    bs = TL.load()
    n = bs[-1]['f1']
    assert n == 1154, n
    new = {}
    for b in bs:
        if b['key'] in keys:
            mod = importlib.import_module('cutC.beats.c%s' % b['key'])
            k = 0
            for f in mod.render(b, {}):
                if k >= b['n']:
                    break
                new[b['f0'] + k] = np.clip(f, 0, 1).astype(np.float32)
                k += 1
            print('beat', b['key'], 'rendered', k, flush=True)
    f0, f1 = prev if prev else (0, n)
    out = os.path.join(core.OUT, 'MAZE_v3_ig_C_bl%s.mp4' % ('_preview' if prev else ''))
    silent = out.replace('.mp4', '_v.mp4')
    enc = core.Encoder(silent, f1 - f0)
    last, worst = None, (0.0, -1)
    for fa, m in enumerate(master_frames()):
        if fa < f0:
            continue
        if fa >= f1:
            break
        f = new.get(fa, m)
        L = float((f[::4, ::4] * LUM).sum(-1).mean())
        if last is not None and abs(L - last) > worst[0]:
            worst = (abs(L - last), fa)
        last = L
        enc.write(f)
    enc.close()
    print('max luminance step %.3f at frame %d%s' % (worst[0], worst[1], '  ** over 0.1 **' if worst[0] > 0.1 else ''))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', silent, '-ss', '%.4f' % (f0 / core.FPS), '-t', '%.4f' % ((f1 - f0) / core.FPS),
                    '-i', AUDIO, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', '-ar', '48000',
                    '-shortest', '-movflags', '+faststart', out], check=True)
    os.remove(silent)
    print('wrote', out)


if __name__ == '__main__':
    main()
