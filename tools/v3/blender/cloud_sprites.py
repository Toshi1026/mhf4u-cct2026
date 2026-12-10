"""案C 06・07 の積雲を Blender（Cycles の体積）で 1 枚ずつ描く → exports/v3/blender/clouds/<key>.npy（線形・乗算済み RGBA）

  blender -b -noaudio --python tools/v3/blender/cloud_sprites.py -- [--only cl0,cl3] [--spp 128] [--scale 100]

雲の並び・高さ・奥行き（視差）・ぶれは、これまでの _column.clouds がそのまま受け持つ（カメラは縦にしか動かないので、
1 枚の絵を動かすのと 3D で撮るのは同じ見え方）。Blender で変わるのは雲そのもの：平らで少し暗い底・日の当たる頭・
カリフラワーのようなもくもく・ふちの細いちぎれ・空からの青い光。
形：numpy で球の集まり（底の帯＋塔＋表面の小さなこぶ）の距離場 → OpenVDB の密度 → シェーダでノイズの浸食。
白さは「線形の明るさ 0.80 まで」（finish_ad の光のにじみで白く光らないように）。
"""
import json
import math
import os
import sys

import bpy
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
OUT = os.path.join(ROOT, 'exports', 'v3', 'blender', 'clouds')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# key: (幅 px, seed, 塔の数, 形)  … _column.CLOUDS（と追加の雲）の並びと同じ鍵
SPECS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cloud_specs.json')))
ASPECT = 0.62          # 高さ ÷ 幅（_column の約束）
BASE_FR = 0.86         # 底は上から 86% の行


def args():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = dict(only=None, spp=128, scale=100, out=OUT)
    for i in range(0, len(a), 2):
        o[a[i].lstrip('-')] = a[i + 1]
    o['spp'], o['scale'] = int(o['spp']), int(o['scale'])
    return o


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(((x / 12.92) if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c)


# ---------------------------------------------------------------- 形（距離場）
def blobs(seed, towers, shape):
    """球の並び (cx, cy, cz, r)。単位：雲の幅＝1。x 横・y 奥・z 上（底 z＝0）。"""
    rng = np.random.default_rng(seed)
    top = ASPECT * BASE_FR - 0.03                  # 絵の上の端まで
    S = []
    if shape == 'flat':                            # 遠くの平たい積雲（層積雲より）
        nb, hmax = 7, 0.16
    elif shape == 'mass':                          # 横に長いかたまり（いくつかがつながった）
        nb, hmax = 9, 0.26
    else:
        nb, hmax = 6, 0.32          # 2026-12-10：細く高い塔は「石の柱」に見えた → 低く広く
    xs = np.linspace(-0.36, 0.36, nb) + rng.normal(0, 0.03, nb)
    for x in xs:                                   # 底の帯
        r = rng.uniform(0.07, 0.12) * (1.0 if shape != 'flat' else 0.8)
        S.append((x, rng.normal(0, 0.04), r * 0.55, r))
    for t in range(towers):                        # 塔（上へ細くなる）
        x0 = rng.uniform(-0.28, 0.28)
        hh = rng.uniform(0.45, 1.0) * hmax
        lean = rng.normal(0, 0.05)
        n = max(2, int(hh / 0.06))
        for k in range(n):
            q = k / max(n - 1, 1)
            r = (0.17 - 0.05 * q) * rng.uniform(0.85, 1.15) * (0.75 if shape == 'flat' else 1.0)
            z = min(0.05 + q * hh, top - r)
            S.append((x0 + lean * q + rng.normal(0, 0.015), rng.normal(0, 0.035), z, r))
    # 表面のこぶ（カリフラワー）：上半分に小さな球
    base = list(S)
    for (cx, cy, cz, r) in base:
        for _ in range(rng.integers(5, 10)):
            v = rng.normal(0, 1, 3)
            v[2] = abs(v[2]) * 1.3 + 0.2
            v /= np.linalg.norm(v)
            rr = r * rng.uniform(0.3, 0.55)
            p = np.array([cx, cy, cz]) + v * r * rng.uniform(0.75, 0.95)
            if p[2] + rr < top:
                S.append((p[0], p[1], p[2], rr))
    S = np.array(S, np.float64)
    # 絵の横の端で切れないように（広い塔にしたら箱の端で縦にまっすぐ切れた）：横に縮めて |x|+r ≤ 0.44 に
    ext = float(np.max(np.abs(S[:, 0]) + S[:, 3]))
    if ext > 0.44:
        S[:, 0] *= 0.44 / ext
        S[:, 3] *= 0.44 / ext
    return S


def density_grid(S, res):
    """距離場（なめらかな和）→ 密度の芽（0 = 表面、1 = 内側 0.05）。底は平ら。"""
    nx = res
    nz = int(res * ASPECT)
    ny = int(res * 0.5)
    vx = 1.0 / nx
    xs = (np.arange(nx) + 0.5) * vx - 0.5
    ys = (np.arange(ny) + 0.5) * vx - 0.25
    zs = (np.arange(nz) + 0.5) * vx - ASPECT * (1 - BASE_FR)      # 底 z=0 が絵の 86% の行
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    k = 0.035
    d = np.full(X.shape, 10.0)
    for cx, cy, cz, r in S:
        di = np.sqrt((X - cx) ** 2 + ((Y - cy) * 1.0) ** 2 + (Z - cz) ** 2) - r
        h = np.clip(0.5 + 0.5 * (di - d) / k, 0, 1)                 # smooth min
        d = di * (1 - h) + d * h - k * h * (1 - h)
    # 平らな底：ゆるい坂で薄れ、高さも少しうねる（包丁で切ったような直線の底に見えた）
    rs = np.random.default_rng(int(abs(S[:, :3]).sum() * 1000) % 100000)
    bz = sum(rs.uniform(0.006, 0.014) * np.sin(X * rs.uniform(9, 30) + Y * rs.uniform(-8, 8) + rs.uniform(0, 6.3)) for _ in range(4))
    d = np.maximum(d, -(Z - bz + 0.015) * 0.3)
    v = np.clip(-d / 0.05, 0, 1) + np.clip(0.02 - np.abs(d), 0, 0.02) * 0
    return v.astype(np.float32), vx, (xs[0] - vx / 2, ys[0] - vx / 2, zs[0] - vx / 2)


def write_vdb(path, v, vx, org):
    import pyopenvdb as vdb
    g = vdb.FloatGrid()
    g.copyFromArray(v)
    g.name = 'density'
    g.transform = vdb.createLinearTransform(voxelSize=vx)
    vdb.write(path, grids=[g])
    return org


# ---------------------------------------------------------------- 場面
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def material(seed):
    m = bpy.data.materials.new('cloud')
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    N, L = t.nodes, t.links
    attr = N.new('ShaderNodeAttribute')
    attr.attribute_name = 'density'
    tc = N.new('ShaderNodeTexCoord')
    def noise(scale, det, rough, w):
        n = N.new('ShaderNodeTexNoise')
        n.noise_dimensions = '4D'
        n.inputs['Scale'].default_value = scale
        n.inputs['Detail'].default_value = det
        n.inputs['Roughness'].default_value = rough
        n.inputs['W'].default_value = w
        L.new(tc.outputs['Object'], n.inputs['Vector'])
        return n.outputs['Fac']
    def math(op, a, b):
        n = N.new('ShaderNodeMath')
        n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]
    n1 = noise(11.0, 6.0, 0.66, seed * 0.37)              # もくもく（大きな浸食）
    n2 = noise(42.0, 4.0, 0.62, seed * 0.91)              # ふちのちぎれ
    n3 = noise(22.0, 3.0, 0.55, seed * 0.53)              # カリフラワーのこぶ
    e = math('ADD', math('ADD', math('MULTIPLY', math('SUBTRACT', n1, 0.5), 0.9), math('MULTIPLY', math('SUBTRACT', n3, 0.5), 0.8)),
             math('MULTIPLY', math('SUBTRACT', n2, 0.5), 0.45))
    dd = math('SUBTRACT', math('MULTIPLY', attr.outputs['Fac'], 3.2), math('ADD', math('MULTIPLY', e, 1.6), 0.35))
    dd = math('MULTIPLY', dd, math('MINIMUM', math('MULTIPLY', attr.outputs['Fac'], 12.0), 1.0))   # 雲の外にノイズの粒を出さない
    cl = N.new('ShaderNodeClamp')
    L.new(dd, cl.inputs['Value'])
    dens = math('MULTIPLY', math('POWER', cl.outputs[0], 0.6), 160.0)
    pv = N.new('ShaderNodeVolumePrincipled')
    pv.inputs['Color'].default_value = (1, 1, 1, 1)
    pv.inputs['Anisotropy'].default_value = 0.45
    L.new(dens, pv.inputs['Density'])
    pv.inputs['Density Attribute'].default_value = ''
    out = N.new('ShaderNodeOutputMaterial')
    L.new(pv.outputs[0], out.inputs['Volume'])
    return m


def world(sc):
    wd = bpy.data.worlds.new('sky')
    sc.world = wd
    wd.use_nodes = True
    t = wd.node_tree
    t.nodes.clear()
    N, L = t.nodes, t.links
    tc = N.new('ShaderNodeTexCoord')
    sp = N.new('ShaderNodeSeparateXYZ')
    L.new(tc.outputs['Generated'], sp.inputs[0])
    mr = N.new('ShaderNodeMapRange')
    mr.inputs['From Min'].default_value = -1.0
    mr.inputs['From Max'].default_value = 1.0
    L.new(sp.outputs[2], mr.inputs['Value'])
    rp = N.new('ShaderNodeValToRGB')
    cr = rp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.0, srgb('6E7A6A') + (1,)    # 下：地面の照り返し（くすんだ緑灰）
    cr.elements[1].position, cr.elements[1].color = 1.0, srgb('3F7FC4') + (1,)    # 上：青空
    e = cr.elements.new(0.5)
    e.color = srgb('A8CDEB') + (1,)                                              # 地平
    L.new(mr.outputs[0], rp.inputs[0])
    bg = N.new('ShaderNodeBackground')
    bg.inputs['Strength'].default_value = 1.25         # かげの側を明るい青灰に（暗い灰色の石に見えた）
    L.new(rp.outputs[0], bg.inputs['Color'])
    out = N.new('ShaderNodeOutputWorld')
    L.new(bg.outputs[0], out.inputs['Surface'])
    ld = bpy.data.lights.new('sun', 'SUN')
    ld.energy = 9.0
    ld.angle = math.radians(0.6)
    ld.color = (1.0, 0.97, 0.92)
    lo = bpy.data.objects.new('sun', ld)
    sc.collection.objects.link(lo)
    # 画面の左上・少し手前から（悪役のキーライトと同じ側）。カメラは +Y を見る
    d = (-0.55, -0.30, 0.78)                         # 左・少し手前・高い（頭が白く、底がかげる）
    from mathutils import Vector
    lo.rotation_euler = (-Vector(d).normalized()).to_track_quat('-Z', 'Y').to_euler()


def setup(sc, o, w, h):
    sc.render.engine = 'CYCLES'
    cy = sc.cycles
    cy.device = 'CPU'
    cy.samples = o['spp']
    cy.use_denoising = True
    cy.denoiser = 'OPENIMAGEDENOISE'
    cy.max_bounces = 12
    cy.volume_bounces = 3                        # 何度も散る光：雲の中が明るく、ふちが銀色に
    cy.transparent_max_bounces = 16
    cy.volume_step_rate = 1.5
    cy.volume_max_steps = 512
    sc.render.film_transparent = True
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = o['scale']
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_mode = 'RGBA'
    sc.render.image_settings.color_depth = '32'
    sc.view_settings.view_transform = 'Standard'


def render_one(key, spec, o):
    w, seed, towers, shape = spec['w'], spec['seed'], spec['towers'], spec.get('shape', 'cumulus')
    h = int(w * ASPECT)
    sc = reset()
    setup(sc, o, w, h)
    world(sc)
    S = blobs(seed, towers, shape)
    res = int(min(260, max(140, w * 0.42)))
    v, vx, org = density_grid(S, res)
    os.makedirs(os.path.join(o['out'], 'vdb'), exist_ok=True)
    vp = os.path.join(o['out'], 'vdb', key + '.vdb')
    write_vdb(vp, v, vx, org)
    vol = bpy.data.volumes.new(key)
    vol.filepath = vp
    ob = bpy.data.objects.new('cloud', vol)
    sc.collection.objects.link(ob)
    ob.location = org
    vol.materials.append(material(seed))
    cd = bpy.data.cameras.new('cam')
    cd.type = 'ORTHO'
    cd.ortho_scale = 1.0
    cd.shift_y = 0.0
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    zc = ASPECT * 0.5 - ASPECT * (1 - BASE_FR)          # 絵のまん中の z
    cam.location = (0.0, -5.0, zc)
    cam.rotation_euler = (math.pi / 2, 0, 0)
    tmp = os.path.join(o['out'], 'exr', key + '.exr')
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(tmp)
    a = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)[::-1]
    np.save(os.path.join(o['out'], key + '.npy'), a.astype(np.float16))
    print('CLOUD %s %dx%d max %.2f' % (key, a.shape[1], a.shape[0], float(a[..., :3].max())), flush=True)


def main():
    o = args()
    keys = list(SPECS) if not o['only'] else o['only'].split(',')
    os.makedirs(o['out'], exist_ok=True)
    for k in keys:
        if not o['only'] and os.path.exists(os.path.join(o['out'], k + '.npy')):
            continue
        render_one(k, SPECS[k], o)


if __name__ == '__main__':
    main()
