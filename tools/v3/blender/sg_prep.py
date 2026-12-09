"""サイネージの写真カットを Blender で描くための下ごしらえ（venv の Python で実行）。

  venv/bin/python tools/v3/blender/sg_prep.py

1) 写真（EXIF の向きを直したもの）を exports/v3/blender/sg/tex_<名前>.png へ
2) 奥行き（Depth Anything V2 Small、Apache-2.0、tools/models/depth_v2s）→ depth_<名前>.npy（相対の視差。大きいほど近い）
3) カットの長さ・構図（build_sg.plan と同じ数字）→ shots.json（blender/sg_scene.py が読む）

奥行きのモデルは `huggingface_hub.snapshot_download('depth-anything/Depth-Anything-V2-Small-hf', local_dir=...)` で入れる
（Base／Large は非商用ライセンスなので使わない）。
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'signage'))
import build_sg as SG  # noqa: E402

OUT = os.path.join(ROOT, 'exports', 'v3', 'blender', 'sg')
MODEL = os.path.join(ROOT, 'tools', 'models', 'depth_v2s')

# 写真ごとの 3D の作り：f_px＝写真の焦点距離（px）、subj＝見せたい物までの距離（m）、far＝窓の外など一番遠い所（m）、
# push＝カットの間にカメラが被写体へ近づく量（m）、fstop＝絞り（35mm 判の換算の画角のレンズとして）
PHOTOS = {
    # iPhone 1x（35mm 換算 24mm、4:3 のセンサーの対角 7140px ↔ 43.27mm）→ 3960px。縦 9:16 に切った写真
    'pasta': dict(src=SG.PASTA, f_px=3960.0, subj=0.75, far=3.5, push=0.06, fstop=4.0, rack=True),
    # 小さく切り出された写真（1108×1477）。画角は 2 倍ズーム相当とみなす
    'cake': dict(src=SG.CAKE, f_px=2050.0, subj=0.55, far=2.5, push=0.035, fstop=3.2, rack=False),
}


def depth(img):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL).eval()
    x = proc(images=img, return_tensors='pt')
    with torch.no_grad():
        d = model(**x).predicted_depth
    d = torch.nn.functional.interpolate(d[None], size=img.size[::-1], mode='bicubic')[0, 0].numpy()
    return d.astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, P in PHOTOS.items():
        im = ImageOps.exif_transpose(Image.open(P['src'])).convert('RGB')
        tp = os.path.join(OUT, 'tex_%s.png' % name)
        if not os.path.exists(tp):
            im.save(tp)
        dp = os.path.join(OUT, 'depth_%s.npy' % name)
        if not os.path.exists(dp):
            np.save(dp, depth(im))
        P['w'], P['h'] = im.size
    shots = {}
    for kind in ('30', '15'):
        total, cuts, dis, _, _ = SG.plan(kind)
        for k, (name, s, e, mk) in enumerate(cuts):
            if name not in PHOTOS:
                continue
            hin = dis[k - 1] // 2 if k > 0 else dis[-1] // 2
            hout = dis[k] - dis[k] // 2
            sh = getattr(mk, 'fallback', mk)()
            P = PHOTOS[name]
            shots['%s%s' % (name, kind)] = dict(
                photo=name, n=(e + hout) - (s - hin), tex='tex_%s.png' % name, depth='depth_%s.npy' % name,
                w=P['w'], h=P['h'], f_px=P['f_px'], subj=P['subj'], far=P['far'], push=P['push'], fstop=P['fstop'], rack=P['rack'],
                x=sh.x, y0=sh.y0, y1=sh.y1, z0=sh.z0, z1=sh.z1, W=SG.W, H=SG.H)
    for v in PHOTOS.values():
        v.pop('src', None)
    json.dump(shots, open(os.path.join(OUT, 'shots.json'), 'w'), indent=1)
    print(json.dumps({k: (v['n'], v['y0'], v['y1']) for k, v in shots.items()}))


if __name__ == '__main__':
    main()
