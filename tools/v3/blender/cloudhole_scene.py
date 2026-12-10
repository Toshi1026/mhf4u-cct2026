"""案C 03 ショット B（地上から真上の雲の層を見上げる。悪役が抜けて丸い穴があく）を Blender（Cycles の体積）で
→ exports/v3/blender/cloudhole/plates/NNNNN.png（abs 215〜230）

  blender -b -noaudio --python tools/v3/blender/cloudhole_scene.py -- [--only 221] [--spp 16] [--scale 75]

カメラ・穴の大きさの時間・雲の高さは、これまでの c03.shot_B / _shots.CAM_B / _field（ALT=1300 m）と同じ。
Blender で変わるのは雲：厚さ 200 m の層（平らな底・もくもくの頭）、下から見た底の灰色と薄いところの明るさ、
穴の壁の厚み・ちぎれ・押しのけられて盛り上がった縁・悪役に引きずられて上へ伸びる雲のえり。
点（悪役）・土くれの筋・揺れ・振り（whip）・明るさのつなぎは、これまでの c03 が板の上に重ねる（_cfx.bl_plate_B）。
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crater_scene as CS                                            # noqa: E402

ROOT = CS.ROOT
OUT = os.path.join(ROOT, 'exports', 'v3', 'blender', 'cloudhole')
F0, F1 = 215, 230                     # abs（ショット B）
ALT, THICK = 1300.0, 200.0
EYE, TGT, UP, FOV = (26.0, 1.2, -230.0), (0.0, ALT, 0.0), (0.0, 0.0, 1.0), 64.0
SUN_OLD = (0.520, 0.588, -0.620)      # _field.SUN（これまでの世界）


def args():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = dict(only=None, spp=16, scale=75, out=os.path.join(OUT, 'plates'))
    for i in range(0, len(a), 2):
        o[a[i].lstrip('-')] = a[i + 1]
    o['spp'], o['scale'] = int(o['spp']), int(o['scale'])
    return o


def hole_at(k):
    """c03.shot_B と同じ（k_in＝3）。"""
    k_in = 3
    hr = 0.0 if k < k_in else 400.0 * (1 - math.exp(-(k - k_in + 0.6) / 3.2))
    rp = min(1.0, max(0.0, (k - k_in) / 3.0))
    if BIG:   # 2026-12-10 レビュー：これまでより小さく（画面の約 44%）力が弱い → 速く大きく開き、少し行き過ぎて戻る
        q = max(k - k_in + 0.6, 0.0)
        hr = 0.0 if k < k_in else 640.0 * (1 - math.exp(-q / 2.0)) * (1 + 0.07 * math.exp(-((q - 4.5) / 1.8) ** 2))
    return hr, rp


BIG = True


def cam_matrix():
    e, t, up = (np.array(v, np.float64) for v in (EYE, TGT, UP))
    f = t - e
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    X, Y, Z = CS.B(r), CS.B(u), -CS.B(f)
    m = Matrix(((X.x, Y.x, Z.x, 0), (X.y, Y.y, Z.y, 0), (X.z, Y.z, Z.z, 0), (0, 0, 0, 1)))
    m.translation = CS.B(e)
    return m


def smooth(nb, lo, hi, x):
    """smoothstep（lo・hi にソケットも使える）。"""
    nd = nb.node('ShaderNodeMapRange')
    nd.interpolation_type = 'SMOOTHSTEP'
    for name, v in (('From Min', lo), ('From Max', hi), ('Value', x)):
        if isinstance(v, (int, float)):
            nd.inputs[name].default_value = v
        else:
            nb.link(v, nd.inputs[name])
    return nd.outputs[0]


def deck_material():
    mat = bpy.data.materials.new('deck')
    nb = CS.NB(mat)
    HR = nb.value(0.0, 'hole_r')
    RP = nb.value(0.0, 'rim')
    T = nb.value(0.0, 't')
    geo = nb.node('ShaderNodeNewGeometry')
    pos = geo.outputs['Position']
    px, py, pz = nb.sep(pos)
    # 層の広がり（_field の sc=520・被覆 0.80 に合わせた大きなまだら）＋ゆがみ
    warp = nb.noise(pos, 1 / 900.0, 3, 0.5)
    # 穴のまわりの雲が外へ押しのけられる（模様を内側から借りる＝外へ流れて見える）
    c0 = nb.node('ShaderNodeCombineXYZ')
    nb.link(px, c0.inputs[0])
    nb.link(py, c0.inputs[1])
    r0n = nb.node('ShaderNodeVectorMath', operation='LENGTH')
    nb.link(c0.outputs[0], r0n.inputs[0])
    r0 = nb.math('MAXIMUM', r0n.outputs['Value'], 1.0)
    push = nb.math('MULTIPLY', nb.math('MULTIPLY', RP.outputs[0], nb.math('MULTIPLY', HR.outputs[0], 0.45)),
                   nb.math('EXPONENT', nb.math('MULTIPLY', -1.0, nb.math('POWER', nb.math('DIVIDE', nb.math('SUBTRACT', r0, HR.outputs[0]),
                                                                                         nb.math('ADD', nb.math('MULTIPLY', HR.outputs[0], 0.9), 60.0)), 2.0))))
    pk = nb.math('DIVIDE', push, r0)
    pw = nb.node('ShaderNodeVectorMath', operation='ADD')
    nb.link(pos, pw.inputs[0])
    wv = nb.node('ShaderNodeCombineXYZ')
    nb.link(nb.math('SUBTRACT', nb.math('MULTIPLY', nb.math('SUBTRACT', warp, 0.5), 600.0), nb.math('MULTIPLY', px, pk)), wv.inputs[0])
    nb.link(nb.math('SUBTRACT', nb.math('MULTIPLY', T.outputs[0], 30.0), nb.math('MULTIPLY', py, pk)), wv.inputs[1])
    nb.link(wv.outputs[0], pw.inputs[1])
    big = nb.noise(pw.outputs[0], 1 / 520.0, 6, 0.55)
    cov = nb.smooth(0.28, 0.52, big)                                     # 被覆：ところどころ青空がのぞく
    vo = nb.node('ShaderNodeTexVoronoi', feature='F1')                   # 層積雲の丸い細胞（まんなかが厚く、間はすき間）
    vo.inputs['Scale'].default_value = 1 / 210.0
    vo.inputs['Randomness'].default_value = 1.0
    nb.link(pw.outputs[0], vo.inputs['Vector'])
    cd_ = nb.math('ADD', vo.outputs['Distance'], nb.math('MULTIPLY', nb.math('SUBTRACT', nb.noise(pos, 1 / 90.0, 4, 0.6), 0.5), 0.45))
    cell = nb.smooth(0.78, 0.30, cd_)
    cov = nb.math('MULTIPLY', cov, nb.math('ADD', 0.15, nb.math('MULTIPLY', cell, 0.95)))
    # 穴のまわりは厚い雲（すき間の中で開くと「もとからのすき間」に見えた）
    near = nb.smooth(820.0, 380.0, r0)                                  # 当たる所のまわりだけ（広げると一面の曇り空になった）
    cov = nb.math('MAXIMUM', cov, nb.math('MULTIPLY', near, nb.math('ADD', 0.35, nb.math('MULTIPLY', cell, 0.65))))
    # 高さ：平らな底（ALT）・もくもくの頭（厚いところほど高い）
    hz = nb.math('DIVIDE', nb.math('SUBTRACT', pz, ALT), THICK)
    topn = nb.noise(pos, 1 / 140.0, 4, 0.6)
    top = nb.math('ADD', 0.35, nb.math('MULTIPLY', nb.math('ADD', nb.math('MULTIPLY', big, 0.9), nb.math('MULTIPLY', topn, 0.5)), 0.6))
    prof = nb.math('MULTIPLY', nb.smooth(0.0, 0.05, hz), smooth(nb, top, nb.math('SUBTRACT', top, 0.25), hz))
    # もくもく（細かい浸食）
    n1 = nb.noise(pos, 1 / 70.0, 5, 0.62)
    n2 = nb.noise(pos, 1 / 18.0, 3, 0.6)
    ero = nb.math('ADD', nb.math('MULTIPLY', nb.math('SUBTRACT', n1, 0.5), 0.9), nb.math('MULTIPLY', nb.math('SUBTRACT', n2, 0.5), 0.35))
    d = nb.math('SUBTRACT', nb.math('MULTIPLY', nb.math('MULTIPLY', prof, cov), 1.6), nb.math('ADD', ero, 0.30))
    # 穴：半径 hole_r（ふちは角度と 3D のノイズでちぎれる）、外へ押しのけられた雲の盛り上がり
    cxy = nb.node('ShaderNodeCombineXYZ')
    nb.link(px, cxy.inputs[0])
    nb.link(py, cxy.inputs[1])
    vl = nb.node('ShaderNodeVectorMath', operation='LENGTH')
    nb.link(cxy.outputs[0], vl.inputs[0])
    r = vl.outputs['Value']
    tear = nb.noise(pos, 1 / 35.0, 4, 0.65)
    hr = HR.outputs[0]
    lobe = nb.noise(pos, 1 / 260.0, 2, 0.5)                              # 大きくゆがんだ形（まん丸のドーナツに見えないように）
    edge = nb.math('MULTIPLY', hr, nb.math('ADD', 1.0, nb.math('ADD', nb.math('MULTIPLY', nb.math('SUBTRACT', tear, 0.5), 0.36),
                                                                  nb.math('MULTIPLY', nb.math('SUBTRACT', lobe, 0.5), 0.75))))
    w = nb.math('MAXIMUM', nb.math('MULTIPLY', hr, 0.02), 4.0)
    keep = smooth(nb, nb.math('SUBTRACT', edge, w), nb.math('ADD', edge, w), r)
    keep = nb.math('MAXIMUM', keep, nb.math('LESS_THAN', hr, 0.5))
    rim_g = nb.math('EXPONENT', nb.math('MULTIPLY', nb.math('POWER', nb.math('DIVIDE', nb.math('SUBTRACT', r, nb.math('MULTIPLY', edge, 1.07)),
                                                                                  nb.math('ADD', nb.math('MULTIPLY', hr, 0.09), 3.0)), 2.0), -1.0))
    bump = nb.math('ADD', 1.0, nb.math('MULTIPLY', nb.math('MULTIPLY', RP.outputs[0], rim_g), 1.1))
    d = nb.math('MULTIPLY', nb.math('MULTIPLY', d, keep), bump)
    # えり：穴の壁から上へ引きずられた雲（層の上 0〜0.5·hole_r、上ほど薄い）
    above = nb.math('SUBTRACT', pz, ALT + THICK * 0.5)
    col_r = nb.math('EXPONENT', nb.math('MULTIPLY', nb.math('POWER', nb.math('DIVIDE', nb.math('SUBTRACT', r, nb.math('MULTIPLY', edge, 1.0)),
                                                                                  nb.math('ADD', nb.math('MULTIPLY', hr, 0.05), 4.0)), 2.0), -1.0))
    col_z = nb.math('MULTIPLY', nb.smooth(-40.0, 10.0, above),
                    nb.math('EXPONENT', nb.math('DIVIDE', nb.math('MAXIMUM', above, 0.0), nb.math('MULTIPLY', nb.math('ADD', hr, 20.0), -0.45))))
    collar = nb.math('MULTIPLY', nb.math('MULTIPLY', nb.math('MULTIPLY', col_r, col_z), RP.outputs[0]),
                     nb.math('SUBTRACT', nb.math('MULTIPLY', nb.noise(pos, 1 / 25.0, 4, 0.65), 1.6), 0.45))
    d = nb.math('MAXIMUM', d, collar)
    cl = nb.node('ShaderNodeClamp')
    nb.link(d, cl.inputs['Value'])
    dens = nb.math('MULTIPLY', nb.math('POWER', cl.outputs[0], 0.8), 0.05)
    pv = nb.node('ShaderNodeVolumePrincipled')
    pv.inputs['Color'].default_value = (1, 1, 1, 1)
    pv.inputs['Anisotropy'].default_value = 0.4
    pv.inputs['Density Attribute'].default_value = ''
    nb.link(dens, pv.inputs['Density'])
    out = nb.node('ShaderNodeOutputMaterial')
    nb.link(pv.outputs[0], out.inputs['Volume'])
    return mat, dict(hr=HR, rp=RP, t=T)


def main():
    o = args()
    sc = CS.reset()
    CS.setup_render(sc, dict(spp=o['spp'], scale=o['scale'], view='Standard', exposure='-0.7'))
    cy = sc.cycles
    cy.volume_bounces = 2
    cy.volume_step_rate = 4.0
    cy.volume_max_steps = 256
    sc.render.use_motion_blur = False
    CS.world_and_light(sc, dict(sun=list(SUN_OLD)))
    # 雲の層（箱）：x, y ±2600 m、z ALT..ALT+THICK＋えりの分
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    box = bpy.context.active_object
    box.scale = (5200, 5200, THICK + 260)
    box.location = (0, 0, ALT + (THICK + 260) / 2 - 2)
    mat, V = deck_material()
    box.data.materials.append(mat)
    cd = bpy.data.cameras.new('cam')
    cd.sensor_fit = 'VERTICAL'
    cd.angle_y = math.radians(FOV)
    cd.clip_start, cd.clip_end = 1.0, 20000.0
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.matrix_world = cam_matrix()
    os.makedirs(o['out'], exist_ok=True)
    frames = list(range(F0, F1 + 1))
    if o['only']:
        frames = [int(x) for x in o['only'].split(',')]
    import time
    for fa in frames:
        path = os.path.join(o['out'], '%05d.png' % fa)
        if os.path.exists(path) and not o['only']:
            continue
        t0 = time.time()
        k = fa - F0
        hr, rp = hole_at(k)
        V['hr'].outputs[0].default_value = hr
        V['rp'].outputs[0].default_value = rp
        V['t'].outputs[0].default_value = k / 30.0
        sc.frame_set(fa)
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print('PLATE %d hole %.0f %.1fs' % (fa, hr, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
