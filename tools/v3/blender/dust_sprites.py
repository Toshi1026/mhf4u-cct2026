"""案C の砂煙の板（6 種）を Blender（Cycles の体積）で描く → exports/v3/blender/dust/d<k>.npy（線形・乗算済み RGBA、正方形）

  blender -b -noaudio --python tools/v3/blender/dust_sprites.py -- [--only 0,3] [--spp 32] [--px 384]

2026-12-10 レビュー：Blender のかたまりの横で、手描きの砂煙（段のある輪郭・光の向きがない・向こうが透ける）がいちばん
作り物に見える。砂煙の置き方・動き・色づけ（_fx.put_puff・_blast.puff・_cfx.dust_items）はそのまま、板の絵だけを
本物の体積に替える：密な芯・日の当たる上・かげる下・ふちの細かいもくもく。光は左上の少し手前から（これまでの板と同じ側）。
_fx.dust_sprites() はこの npy があればそれを読み、なければこれまでの手描きの板を使う。
"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloud_sprites as CS  # noqa: E402

ROOT = CS.ROOT
OUT = os.path.join(ROOT, 'exports', 'v3', 'blender', 'dust')


def args():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = dict(only=None, spp=32, px=384, scale=100, out=OUT)
    for i in range(0, len(a), 2):
        o[a[i].lstrip('-')] = a[i + 1]
    o['spp'], o['px'] = int(o['spp']), int(o['px'])
    return o


def blobs(k):
    """球の並び (cx, cy, cz, r)。絵の正方形 = x・z とも -0.5..0.5。中心はこれまでの板と同じ（横 0.5・上から 0.55 の行）。"""
    rng = np.random.default_rng(700 + k)
    S = []
    for _ in range(rng.integers(10, 15)):                  # かたまり（大小 約 4:1。同じ大きさの球だと綿・風船に見えた）
        cx, cz = rng.uniform(-0.2, 0.2), rng.uniform(-0.17, 0.14) - 0.05
        S.append((cx, rng.normal(0, 0.05), cz, 0.05 + 0.15 * rng.uniform(0, 1) ** 1.6))
    base = list(S)
    for (cx, cy, cz, r) in base:                           # もくもく（表面の小さな球。上・横に多い）
        for _ in range(rng.integers(6, 11)):
            v = rng.normal(0, 1, 3)
            v[2] = v[2] * 0.8 + 0.35
            v /= np.linalg.norm(v)
            rr = r * rng.uniform(0.28, 0.5)
            p = np.array([cx, cy, cz]) + v * r * rng.uniform(0.7, 0.95)
            if np.all(np.abs(p[[0, 2]]) + rr < 0.47):
                S.append((p[0], p[1], p[2], rr))
    return np.array(S, np.float64)


def density_grid(S, res):
    vx = 1.0 / res
    xs = (np.arange(res) + 0.5) * vx - 0.5
    ys = (np.arange(res // 2) + 0.5) * vx - 0.25
    X, Y, Z = np.meshgrid(xs, ys, xs, indexing='ij')
    k = 0.045
    d = np.full(X.shape, 10.0)
    for cx, cy, cz, r in S:
        di = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2) - r
        h = np.clip(0.5 + 0.5 * (di - d) / k, 0, 1)
        d = di * (1 - h) + d * h - k * h * (1 - h)
    v = np.clip(-d / 0.08, 0, 1)                           # 芯ほど濃い（雲より厚いふち）
    return v.astype(np.float32), vx, (xs[0] - vx / 2, ys[0] - vx / 2, xs[0] - vx / 2)


def material(k):
    m = bpy.data.materials.new('dust')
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

    def mth(op, a, b):
        n = N.new('ShaderNodeMath')
        n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    n1 = noise(7.0, 5.0, 0.62, k * 0.41)                  # 大きなもくもく
    n3 = noise(16.0, 4.0, 0.6, k * 0.29)                  # 中くらいのこぶ
    n2 = noise(38.0, 4.0, 0.6, k * 0.77)                  # ふちの細かいちぎれ
    e = mth('ADD', mth('ADD', mth('MULTIPLY', mth('SUBTRACT', n1, 0.5), 1.4), mth('MULTIPLY', mth('SUBTRACT', n3, 0.5), 0.9)),
            mth('MULTIPLY', mth('SUBTRACT', n2, 0.5), 0.6))
    a = attr.outputs['Fac']
    dd = mth('SUBTRACT', mth('MULTIPLY', a, 2.6), mth('ADD', mth('MULTIPLY', e, 1.4), 0.30))
    dd = mth('MULTIPLY', dd, mth('MINIMUM', mth('MULTIPLY', a, 10.0), 1.0))
    cl = N.new('ShaderNodeClamp')
    L.new(dd, cl.inputs['Value'])
    dens = mth('MULTIPLY', mth('POWER', cl.outputs[0], 0.8), 110.0)
    pv = N.new('ShaderNodeVolumePrincipled')
    pv.inputs['Color'].default_value = (0.78, 0.78, 0.78, 1)   # 砂ぼこりは雲より光を吸う（かげが深い）
    pv.inputs['Anisotropy'].default_value = 0.25
    pv.inputs['Density Attribute'].default_value = ''
    L.new(dens, pv.inputs['Density'])
    out = N.new('ShaderNodeOutputMaterial')
    L.new(pv.outputs[0], out.inputs['Volume'])
    return m


def light(sc):
    wd = bpy.data.worlds.new('amb')
    sc.world = wd
    wd.use_nodes = True
    bg = wd.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (0.55, 0.60, 0.68, 1)   # 空からの弱い青い光（かげの側）
    bg.inputs['Strength'].default_value = 0.22
    ld = bpy.data.lights.new('sun', 'SUN')
    ld.energy = 9.5                                          # 日なたとかげの差を強く（のっぺりした綿に見えた）
    ld.angle = math.radians(2.0)
    ld.color = (1.0, 0.97, 0.92)
    lo = bpy.data.objects.new('sun', ld)
    sc.collection.objects.link(lo)
    from mathutils import Vector
    d = Vector((-0.55, -0.45, 0.70))                        # 左上・少し手前（これまでの板の「左上が明るい」と同じ）
    lo.rotation_euler = (-d.normalized()).to_track_quat('-Z', 'Y').to_euler()


def render_one(k, o):
    sc = CS.reset()
    CS.setup(sc, o, o['px'], o['px'])
    sc.render.resolution_percentage = 100
    light(sc)
    v, vx, org = density_grid(blobs(k), 150)
    os.makedirs(os.path.join(o['out'], 'vdb'), exist_ok=True)
    vp = os.path.join(o['out'], 'vdb', 'd%d.vdb' % k)
    CS.write_vdb(vp, v, vx, org)
    vol = bpy.data.volumes.new('d%d' % k)
    vol.filepath = vp
    ob = bpy.data.objects.new('dust', vol)
    sc.collection.objects.link(ob)
    ob.location = org
    vol.materials.append(material(k))
    cd = bpy.data.cameras.new('cam')
    cd.type = 'ORTHO'
    cd.ortho_scale = 1.0
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.location = (0.0, -5.0, 0.0)
    cam.rotation_euler = (math.pi / 2, 0, 0)
    tmp = os.path.join(o['out'], 'exr', 'd%d.exr' % k)
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(tmp)
    a = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)[::-1]
    np.save(os.path.join(o['out'], 'd%d.npy' % k), a.astype(np.float16))
    print('DUST d%d max %.2f amax %.2f' % (k, float(a[..., :3].max()), float(a[..., 3].max())), flush=True)


def main():
    o = args()
    ks = range(6) if not o['only'] else [int(x) for x in o['only'].split(',')]
    os.makedirs(o['out'], exist_ok=True)
    for k in ks:
        if not o['only'] and os.path.exists(os.path.join(o['out'], 'd%d.npy' % k)):
            continue
        render_one(k, o)


if __name__ == '__main__':
    main()
