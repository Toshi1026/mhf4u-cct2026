"""案C ショット C（03 の最後の引き〜04）・D（05）を Blender（Cycles）で描く → exports/v3/blender/crater/plates/NNNNN.png

  blender -b -noaudio --python tools/v3/blender/crater_scene.py -- [--frames 231-381] [--spp 16] [--scale 100] [--only 256,370]

形と時間は export_crater.py が書き出した値（geo.npz・frames.json）をそのまま使う（これまでの絵と同じクレーター・同じ地割れ・
同じかたまりの軌道・同じゾウの並び・同じカメラ）。Blender で変わるのは見え方：本物の日の光と影・空からの光・
体積の砂煙（ドーム・転がる輪・地割れの前線の砂ぼこり・くすぶる煙）・立体のかたまりとゾウ・空気遠近。
テロップ・揺れ・グレイン・振り（whip）は、これまでのビートのコード（c03・c04・c05）が板の上に重ねる（_cfx.frame_C の板の差し替え）。

座標：これまでの世界（x 東・y 上・z 南）→ Blender（x 東・y 北・z 上）＝ (x, -z, y)。
白く光らせない（平均の明るさの差は 1 フレーム 0.1 以内）。水・建物・道は描かない。
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
DATA = os.path.join(ROOT, 'exports', 'v3', 'blender', 'crater')


def args():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = dict(frames=None, spp=16, scale=100, only=None, out=os.path.join(DATA, 'plates'), save=None, vols='none',
             view='Standard', exposure='-0.7')
    i = 0
    while i < len(a):
        k = a[i].lstrip('-')
        o[k] = a[i + 1]
        i += 2
    o['spp'], o['scale'] = int(o['spp']), int(o['scale'])
    return o


def B(p):
    """これまでの世界 → Blender。"""
    return Vector((float(p[0]), -float(p[2]), float(p[1])))


def srgb(h):
    h = h.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(((x / 12.92) if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c) + (1.0,)


# ---------------------------------------------------------------- ノードの小道具
class NB:
    def __init__(self, mat):
        mat.use_nodes = True
        self.t = mat.node_tree
        self.t.nodes.clear()
        self.n = self.t.nodes
        self.l = self.t.links

    def node(self, kind, **kw):
        nd = self.n.new(kind)
        for k, v in kw.items():
            if k.startswith('in_'):
                nd.inputs[k[3:].replace('_', ' ')].default_value = v
            else:
                setattr(nd, k, v)
        return nd

    def link(self, a, b):
        self.l.new(a, b)

    def math(self, op, a, b=None, clamp=False):
        nd = self.n.new('ShaderNodeMath')
        nd.operation = op
        nd.use_clamp = clamp
        for idx, v in ((0, a), (1, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                nd.inputs[idx].default_value = v
            else:
                self.l.new(v, nd.inputs[idx])
        return nd.outputs[0]

    def mix(self, fac, a, b):
        nd = self.n.new('ShaderNodeMix')
        nd.data_type = 'RGBA'
        ins = [s for s in nd.inputs if s.type == 'RGBA']
        fi = nd.inputs[0]
        for sock, v in ((fi, fac), (ins[0], a), (ins[1], b)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            elif isinstance(v, tuple):
                sock.default_value = v
            else:
                self.l.new(v, sock)
        return [s for s in nd.outputs if s.type == 'RGBA'][0]

    def scale_rgb(self, a, k):
        nd = self.n.new('ShaderNodeVectorMath')
        nd.operation = 'SCALE'
        self.l.new(a, nd.inputs[0])
        if isinstance(k, (int, float)):
            nd.inputs['Scale'].default_value = k
        else:
            self.l.new(k, nd.inputs['Scale'])
        return nd.outputs[0]

    def value(self, v=0.0, label=''):
        nd = self.n.new('ShaderNodeValue')
        nd.outputs[0].default_value = v
        nd.label = label
        return nd

    def sep(self, v):
        nd = self.n.new('ShaderNodeSeparateXYZ')
        self.l.new(v, nd.inputs[0])
        return nd.outputs

    def noise(self, vec, scale, detail=4.0, rough=0.55, w=None, dim='3D'):
        nd = self.n.new('ShaderNodeTexNoise')
        nd.noise_dimensions = dim if w is None else '4D'
        nd.inputs['Scale'].default_value = scale
        nd.inputs['Detail'].default_value = detail
        nd.inputs['Roughness'].default_value = rough
        self.l.new(vec, nd.inputs['Vector'])
        if w is not None:
            if isinstance(w, (int, float)):
                nd.inputs['W'].default_value = w
            else:
                self.l.new(w, nd.inputs['W'])
        return nd.outputs['Fac']

    def ramp(self, fac, stops, interp='LINEAR'):
        nd = self.n.new('ShaderNodeValToRGB')
        cr = nd.color_ramp
        cr.interpolation = interp
        while len(cr.elements) > 1:
            cr.elements.remove(cr.elements[-1])
        cr.elements[0].position = stops[0][0]
        cr.elements[0].color = stops[0][1]
        for p, c in stops[1:]:
            e = cr.elements.new(p)
            e.color = c
        self.l.new(fac, nd.inputs[0])
        return nd.outputs[0]

    def smooth(self, lo, hi, x):
        """smoothstep(lo, hi, x)（lo > hi も可）。"""
        nd = self.n.new('ShaderNodeMapRange')
        nd.interpolation_type = 'SMOOTHSTEP'
        nd.inputs['From Min'].default_value = lo
        nd.inputs['From Max'].default_value = hi
        self.l.new(x, nd.inputs['Value'])
        return nd.outputs[0]

    def image(self, img, vec, interp='Linear'):
        nd = self.n.new('ShaderNodeTexImage')
        nd.image = img
        nd.interpolation = interp
        nd.extension = 'CLIP'
        self.l.new(vec, nd.inputs['Vector'])
        return nd.outputs['Color']

    def uv_of(self, pos, half):
        """世界の位置 → 上から見た格子の UV（±half m → 0..1）。"""
        m = self.n.new('ShaderNodeMapping')
        m.inputs['Location'].default_value = (0.5, 0.5, 0.0)
        m.inputs['Scale'].default_value = (0.5 / half, 0.5 / half, 0.0)
        self.l.new(pos, m.inputs['Vector'])
        return m.outputs[0]


def np_image(name, arr):
    """(n, n) の float → Blender の画像（行は上下を反転：これまでの行 i ↔ z 南 ↔ Blender の -y）。"""
    a = np.asarray(arr, np.float32)[::-1]
    h, w = a.shape
    img = bpy.data.images.new(name, w, h, alpha=False, float_buffer=True, is_data=True)
    px = np.zeros((h, w, 4), np.float32)
    px[..., 0] = a
    px[..., 1] = a
    px[..., 2] = a
    px[..., 3] = 1
    img.colorspace_settings.name = 'Non-Color'          # 先に（画素を入れたあとで変えると、作った画像が空に戻る）
    img.pixels.foreach_set(px.ravel())
    return img


TEX = os.path.join(ROOT, 'exports', 'v3', 'blender', 'tex')     # Poly Haven（CC0）の写真テクスチャ
TEX_MEAN = {'aerial_grass_rock_diff_4k': (0.1807, 0.1289, 0.0300), 'rock_face_diff_2k': (0.1221, 0.0617, 0.0318),
            'brown_mud_rocks_01_diff_2k': (0.1054, 0.0810, 0.0503), 'leafy_grass_diff_2k': (0.3241, 0.2387, 0.1089)}


def photo(nb, name, vec, tile, k, rot=0.0, box=False, fade=None, chroma=1.0):
    """写真テクスチャの「細部だけ」：色 ÷ 平均 を k だけ効かせた倍率（大きな色は手で決めた色のまま）と、明るさ（バンプ用）。"""
    img = bpy.data.images.get(name) or bpy.data.images.load(os.path.join(TEX, name + '.jpg'))
    m = nb.node('ShaderNodeMapping')
    m.inputs['Scale'].default_value = (1 / tile, 1 / tile, 1 / tile)
    m.inputs['Rotation'].default_value = (0, 0, rot)
    m.inputs['Location'].default_value = (0.37 * rot, 0.61 * rot, 0)
    nb.link(vec, m.inputs['Vector'])
    t = nb.node('ShaderNodeTexImage')
    t.image = img
    t.extension = 'REPEAT'
    t.interpolation = 'Linear'
    if box:
        t.projection = 'BOX'
        t.projection_blend = 0.35
    nb.link(m.outputs[0], t.inputs['Vector'])
    bw = nb.node('ShaderNodeRGBToBW')
    nb.link(t.outputs['Color'], bw.inputs[0])
    lum = nb.math('DIVIDE', bw.outputs[0], sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), TEX_MEAN[name])))
    # 倍率：明るさの比（ほとんど）＋色の比（少し・はみ出しは切る：灰色の石が青く転ばないように）
    dv = nb.node('ShaderNodeVectorMath', operation='DIVIDE')
    nb.link(t.outputs['Color'], dv.inputs[0])
    dv.inputs[1].default_value = TEX_MEAN[name]
    dl = nb.node('ShaderNodeVectorMath', operation='DIVIDE')
    nb.link(dv.outputs[0], dl.inputs[0])
    cl = nb.node('ShaderNodeCombineXYZ')
    for i in range(3):
        nb.link(nb.math('MAXIMUM', lum, 0.05), cl.inputs[i])
    nb.link(cl.outputs[0], dl.inputs[1])
    hue = nb.node('ShaderNodeVectorMath', operation='MINIMUM')
    nb.link(dl.outputs[0], hue.inputs[0])
    hue.inputs[1].default_value = (1.35, 1.35, 1.35)
    hue2 = nb.node('ShaderNodeVectorMath', operation='MAXIMUM')
    nb.link(hue.outputs[0], hue2.inputs[0])
    hue2.inputs[1].default_value = (0.7, 0.7, 0.7)
    hue3 = nb.mix(0.35 * chroma, (1.0, 1.0, 1.0, 1.0), hue2.outputs[0])
    ratio = nb.scale_rgb(hue3, lum)
    kk = k if fade is None else nb.math('MULTIPLY', fade, k)
    ratio = nb.mix(kk, (1.0, 1.0, 1.0, 1.0), ratio)
    return ratio, lum


def mul_rgb(nb, a, b):
    nd = nb.node('ShaderNodeVectorMath', operation='MULTIPLY')
    nb.link(a, nd.inputs[0])
    nb.link(b, nd.inputs[1])
    return nd.outputs[0]


# ---------------------------------------------------------------- 場面
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    return sc


def grid_mesh(name, Hm, cell):
    n0 = Hm.shape[0]
    c = (np.arange(n0, dtype=np.float64) - n0 / 2 + 0.5) * cell
    # 外へ：間をだんだん広げた輪を足して地平（16km）まで 1 枚のつながった地面に（つなぎ目の線が出ないように）
    ext, far = 48, 16000.0
    lo, hi = 1.0001, 2.0
    for _ in range(60):
        q = (lo + hi) / 2
        if cell * q * (q ** ext - 1) / (q - 1) < far - c[-1]:
            lo = q
        else:
            hi = q
    steps = np.cumsum(cell * q ** np.arange(1, ext + 1))
    c = np.concatenate([-c[-1] - steps[::-1], c, c[-1] + steps])
    Hm = np.pad(Hm, ext, mode='constant', constant_values=0.0)
    n = len(c)
    X, Yb = np.meshgrid(c, -c)                      # 行 i ↔ z＝c[i] ↔ Blender y＝-c[i]
    co = np.stack([X, Yb, Hm], -1).reshape(-1, 3).astype(np.float32)
    ii = np.arange(n * n).reshape(n, n)
    a, b, cc, d = ii[:-1, :-1], ii[:-1, 1:], ii[1:, 1:], ii[1:, :-1]
    quads = np.stack([a, d, cc, b], -1).reshape(-1, 4)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co))
    me.vertices.foreach_set('co', co.ravel())
    me.loops.add(quads.size)
    me.loops.foreach_set('vertex_index', quads.ravel().astype(np.int32))
    me.polygons.add(len(quads))
    me.polygons.foreach_set('loop_start', (np.arange(len(quads)) * 4).astype(np.int32))
    me.polygons.foreach_set('loop_total', np.full(len(quads), 4, np.int32))
    me.update(calc_edges=True)
    me.validate()
    me.polygons.foreach_set('use_smooth', np.ones(len(quads), bool))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def annulus(name, r0, r1, seg=256, rings=24):
    rs = r0 * (r1 / r0) ** (np.arange(rings + 1) / rings)
    th = np.arange(seg) * 2 * np.pi / seg
    co = np.stack([np.outer(rs, np.cos(th)), np.outer(rs, np.sin(th)), np.full((rings + 1, seg), -0.002)], -1)
    co = co.reshape(-1, 3)
    faces = []
    for i in range(rings):
        for j in range(seg):
            k = (j + 1) % seg
            faces.append((i * seg + j, i * seg + k, (i + 1) * seg + k, (i + 1) * seg + j))
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], faces)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


SUN_E = 3.6                      # 日なたの平らな地面 ≒ 色 × 1.0（Cycles は 色 × 強さ × cos / π。高さ 52° で cos≈0.79）
AMB = 0.7                       # 空の光
SUN_EL = 46.0                    # 日の高さ（度）

STRATA = [(0.6, '43382D'), (-2.4, '7A6A57'), (-5.2, '948573'), (-6.8, '665F56'), (-9.8, '847C70'), (-11.2, '57524C'),
          (-13.8, '76706A'), (-15.0, '4C4844')]


def ground_material(geo, meta):
    """草原・放出物・クレーターの内壁（層）・岩・地割れ（時刻 g で走る）・衝撃波の前線（立った草 → 倒れた草）・空気遠近。"""
    mat = bpy.data.materials.new('ground')
    nb = NB(mat)
    G = nb.value(0.0, 'g')
    SW = nb.value(3000.0, 'sweep')
    cr = meta['crater']
    half_c = cr['N'] * cr['cell'] / 2
    half_k = meta['crack']['ng'] * meta['crack']['cell'] / 2
    geo_n = nb.node('ShaderNodeNewGeometry')
    pos = geo_n.outputs['Position']
    px, py, pz = nb.sep(pos)
    uvc = nb.uv_of(pos, half_c)
    uvk = nb.uv_of(pos, half_k)
    ej = nb.sep(nb.image(np_image('ej', geo['ej']), uvc))[0]
    bowl = nb.sep(nb.image(np_image('bowl', geo['bowl']), uvc))[0]
    rock = nb.sep(nb.image(np_image('rock', geo['rock']), uvc))[0]
    A = nb.sep(nb.image(np_image('crackA', np.minimum(geo['A'], 1e4)), uvk, 'Closest'))[0]
    ck = nb.sep(nb.image(np_image('crackC', geo['c']), uvk))[0]
    dk = nb.sep(nb.image(np_image('crackD', geo['dark']), uvk))[0]
    sk = nb.sep(nb.image(np_image('crackS', geo['s']), uvk))[0]
    vl = nb.node('ShaderNodeVectorMath', operation='LENGTH')
    cxy = nb.node('ShaderNodeCombineXYZ')
    nb.link(px, cxy.inputs[0])
    nb.link(py, cxy.inputs[1])
    nb.link(cxy.outputs[0], vl.inputs[0])
    r = vl.outputs['Value']
    th = nb.math('ARCTAN2', py, px)
    # 草：濃淡のまだら（大・中・小）
    n_big = nb.noise(pos, 0.004, 3, 0.6)
    n_mid = nb.noise(pos, 0.05, 3, 0.6)
    n_fine = nb.noise(pos, 0.9, 2, 0.5)
    # 2026-12-10：オリーブ寄り（青緑の草と青い空気遠近が重なって遠くが海のような青緑に見えた）
    gcol = nb.ramp(n_big, [(0.32, srgb('3B5428')), (0.5, srgb('56702F')), (0.7, srgb('7F8C4E'))])
    gcol = nb.mix(nb.math('MULTIPLY', nb.math('SUBTRACT', n_mid, 0.35), 0.8, clamp=True), gcol, srgb('9AA466'))
    gcol = nb.mix(nb.math('MULTIPLY', nb.math('SUBTRACT', 0.55, n_fine), 1.2, clamp=True), gcol, srgb('2C3D22'))
    # なぎ倒れた草（前線の内側）：放射の筋・葉の裏のつや
    pol = nb.node('ShaderNodeCombineXYZ')
    nb.link(nb.math('DIVIDE', r, 40.0), pol.inputs[0])
    nb.link(nb.math('MULTIPLY', th, 90.0), pol.inputs[1])
    st = nb.noise(pol.outputs[0], 1.0, 3, 0.5)
    flat = nb.mix(st, srgb('6A8650'), srgb('A9B985'))
    flat = nb.mix(0.28, gcol, flat)
    inside = nb.math('MULTIPLY', nb.smooth(25.0, -25.0, nb.math('SUBTRACT', r, SW.outputs[0])),
                     nb.smooth(40.0, 70.0, r))
    grass = nb.mix(inside, gcol, flat)
    # 写真の細部：草（15m と 37m の 2 枚を大きなまだらで混ぜてくり返しを消す）
    camd0 = nb.node('ShaderNodeCameraData')
    gfade = nb.math('EXPONENT', nb.math('MULTIPLY', camd0.outputs['View Distance'], -1 / 1400.0))
    ga, gla = photo(nb, 'aerial_grass_rock_diff_4k', pos, 15.0, 0.8, fade=gfade, chroma=0.5)
    gb, glb = photo(nb, 'aerial_grass_rock_diff_4k', pos, 37.0, 0.8, rot=1.1, fade=gfade, chroma=0.5)
    gsel = nb.smooth(0.42, 0.58, nb.noise(pos, 0.012, 2, 0.5))
    gdet = nb.mix(gsel, ga, gb)
    glum = nb.math('ADD', nb.math('MULTIPLY', gla, nb.math('SUBTRACT', 1.0, gsel)), nb.math('MULTIPLY', glb, gsel))
    grass = mul_rgb(nb, grass, gdet)
    # 放出物：表土と粘土のまだら
    n1 = nb.noise(pos, 1 / 6.0, 4, 0.55)
    n2 = nb.noise(pos, 1 / 1.4, 3, 0.55)
    ejc = nb.mix(n1, srgb('463A2F'), srgb('7A6C5A'))
    ejc = nb.scale_rgb(ejc, nb.math('ADD', 0.75, nb.math('MULTIPLY', n2, 0.45)))
    # 内壁：ゆがんだ層（高さ）
    warp = nb.math('ADD', pz, nb.math('MULTIPLY', nb.math('SUBTRACT', n1, 0.5), 2.4))
    hz = nb.math('DIVIDE', nb.math('SUBTRACT', warp, -16.0), 17.5, clamp=True)       # -16..1.5 m → 0..1
    stops = sorted([((y0 + 16.0) / 17.5, srgb(c)) for y0, c in STRATA], key=lambda s: s[0])
    wall = nb.ramp(hz, [(max(0.0, p - 0.0), c) for p, c in stops], 'EASE')
    floor_k = nb.smooth(-8.0, -12.0, pz)
    rub = nb.mix(n2, srgb('7E715F'), srgb('9E907A'))        # 底：砕けた岩と砂（明るめ → 暗いゾウが浮く）
    inner = nb.mix(floor_k, wall, rub)
    soil = nb.mix(nb.math('GREATER_THAN', bowl, 0.5), ejc, inner)
    # 写真の細部：急な壁は削れた土の崖、ほかは石まじりの土（箱投影で壁でも伸びない）
    gn = nb.node('ShaderNodeNewGeometry')
    steep = nb.smooth(0.88, 0.55, nb.sep(gn.outputs['Normal'])[2])
    wr, wl = photo(nb, 'rock_face_diff_2k', pos, 5.0, 0.9, box=True)
    mr, ml = photo(nb, 'brown_mud_rocks_01_diff_2k', pos, 2.6, 0.55, box=True)
    sdet = nb.mix(steep, mr, wr)
    slum = nb.math('ADD', nb.math('MULTIPLY', ml, nb.math('SUBTRACT', 1.0, steep)), nb.math('MULTIPLY', wl, steep))
    soil = mul_rgb(nb, soil, sdet)
    cover = nb.math('MAXIMUM', bowl, nb.smooth(0.35, 0.80, nb.math('MULTIPLY', ej, nb.math('ADD', 0.55, nb.math('MULTIPLY', n1, 0.8)))))
    col = nb.mix(cover, grass, soil)
    rockc = nb.scale_rgb(nb.mix(nb.noise(pos, 2.0, 3, 0.6), srgb('5E5A55'), srgb('8A857E')), 1.0)
    col = nb.mix(nb.math('MULTIPLY', rock, 1.4, clamp=True), col, rockc)
    # 地割れ（年齢＝g − 到達）
    age = nb.math('SUBTRACT', G.outputs[0], A)
    jg = nb.math('MULTIPLY', nb.math('SUBTRACT', nb.noise(pos, 1.3, 3, 0.7), 0.5), 0.45)     # 割れ目のふちをぎざぎざに
    rc = nb.math('DIVIDE', age, 3.0, clamp=True)
    rs = nb.math('MULTIPLY', nb.math('DIVIDE', age, 6.0, clamp=True),
                 nb.math('ADD', 0.55, nb.math('MULTIPLY', nb.math('DIVIDE', age, 18.0, clamp=True), 0.45)))
    col = nb.mix(nb.math('MULTIPLY', nb.math('MULTIPLY', sk, rs), 0.62), col, srgb('5B4938'))
    col = nb.mix(nb.math('MULTIPLY', nb.math('MULTIPLY', nb.math('SUBTRACT', ck, dk, clamp=True), rc), 0.55), col, srgb('8C7862'))
    col = nb.mix(nb.math('MULTIPLY', nb.math('MULTIPLY', nb.math('MAXIMUM', nb.smooth(0.3, 0.85, nb.math('ADD', dk, jg)), nb.math('MULTIPLY', nb.smooth(0.45, 1.0, nb.math('ADD', ck, jg)), 0.5)), rc), 0.9), col,
                 srgb('2A2018'))
    # 地割れのへこみ（バンプ）
    hgt = nb.math('MULTIPLY', nb.math('MULTIPLY', ck, rc), -1.0)
    tl = nb.math('ADD', nb.math('MULTIPLY', glum, nb.math('SUBTRACT', 1.0, cover)), nb.math('MULTIPLY', slum, cover))
    tb = nb.node('ShaderNodeBump', in_Strength=0.6, in_Distance=0.04)
    nb.link(tl, tb.inputs['Height'])
    bump = nb.node('ShaderNodeBump', in_Strength=0.9, in_Distance=0.6)
    nb.link(hgt, bump.inputs['Height'])
    nb.link(tb.outputs[0], bump.inputs['Normal'])
    bsdf = nb.node('ShaderNodeBsdfPrincipled', in_Roughness=0.92)
    bsdf.inputs['Specular IOR Level'].default_value = 0.25
    nb.link(col, bsdf.inputs['Base Color'])
    nb.link(bump.outputs[0], bsdf.inputs['Normal'])
    # 空気遠近（遠いほど地平の空の色へ）
    camd = nb.node('ShaderNodeCameraData')
    fog = nb.math('SUBTRACT', 1.0, nb.math('EXPONENT', nb.math('MULTIPLY', camd.outputs['View Distance'], -1 / 7000.0)))
    em = nb.node('ShaderNodeEmission', in_Strength=1.0)
    em.inputs['Color'].default_value = tuple(x * 0.95 for x in srgb('CBD5D8')[:3]) + (1,)
    mx = nb.node('ShaderNodeMixShader')
    nb.link(fog, mx.inputs[0])
    nb.link(bsdf.outputs[0], mx.inputs[1])
    nb.link(em.outputs[0], mx.inputs[2])
    out = nb.node('ShaderNodeOutputMaterial')
    nb.link(mx.outputs[0], out.inputs['Surface'])
    mat.cycles.emission_sampling = 'NONE'          # 空気遠近の発光で地面全体が「光源」にならないように（ものすごく遅くなる）
    return mat, dict(g=G, sweep=SW)


def volume_material(name, kind, geo=None, meta=None):
    """砂煙の体積。kind：dome（球の中）・ring（地面を転がる輪）・crack（地割れの前線の砂ぼこり）・smoke（底のくすぶり）。"""
    mat = bpy.data.materials.new(name)
    nb = NB(mat)
    A_ = nb.value(0.0, 'a')
    G = nb.value(0.0, 'g')
    Rv = nb.value(100.0, 'R')
    tc = nb.node('ShaderNodeTexCoord')
    geo_n = nb.node('ShaderNodeNewGeometry')
    wpos = geo_n.outputs['Position']
    wx, wy, wz = nb.sep(wpos)
    w = nb.math('MULTIPLY', G.outputs[0], 0.015)
    if kind == 'dome':
        lp = tc.outputs['Object']
        ln = nb.node('ShaderNodeVectorMath', operation='LENGTH')
        nb.link(lp, ln.inputs[0])
        edge = nb.smooth(1.0, 0.55, ln.outputs['Value'])
        nz = nb.noise(lp, 2.2, 6, 0.62, w=w)
        sh = nb.smooth(0.42, 0.68, nz)
        dens = nb.math('MULTIPLY', nb.math('MULTIPLY', edge, sh), 0.055)
        col = srgb('D9C6AC')
    elif kind == 'ring':
        cxy = nb.node('ShaderNodeCombineXYZ')
        nb.link(wx, cxy.inputs[0])
        nb.link(wy, cxy.inputs[1])
        ln = nb.node('ShaderNodeVectorMath', operation='LENGTH')
        nb.link(cxy.outputs[0], ln.inputs[0])
        width = nb.math('ADD', nb.math('MULTIPLY', Rv.outputs[0], 0.10), 18.0)
        d = nb.math('DIVIDE', nb.math('SUBTRACT', ln.outputs['Value'], Rv.outputs[0]), width)
        band = nb.math('EXPONENT', nb.math('MULTIPLY', nb.math('MULTIPLY', d, d), -1.0))
        hh = nb.math('ADD', nb.math('MULTIPLY', Rv.outputs[0], 0.05), 10.0)
        vert = nb.math('EXPONENT', nb.math('DIVIDE', wz, nb.math('MULTIPLY', hh, -1.0)))
        nz = nb.noise(wpos, 0.035, 5, 0.6, w=w)
        sh = nb.smooth(0.38, 0.66, nz)
        dens = nb.math('MULTIPLY', nb.math('MULTIPLY', nb.math('MULTIPLY', band, vert), sh), 0.05)
        col = srgb('DDCDB6')
    elif kind == 'crack':
        half_k = meta['crack']['ng'] * meta['crack']['cell'] / 2
        uvk = nb.uv_of(wpos, half_k)
        A = nb.sep(nb.image(bpy.data.images['crackA'], uvk, 'Closest'))[0]
        sk = nb.sep(nb.image(bpy.data.images['crackS'], uvk))[0]
        age = nb.math('SUBTRACT', G.outputs[0], A)
        win = nb.math('MULTIPLY', nb.smooth(0.0, 2.0, age), nb.smooth(16.0, 4.0, age))
        hh = nb.math('ADD', 1.0, nb.math('MULTIPLY', nb.math('MAXIMUM', age, 0.0), 0.35))
        vert = nb.math('EXPONENT', nb.math('DIVIDE', wz, nb.math('MULTIPLY', hh, -1.0)))
        nz = nb.noise(wpos, 0.25, 4, 0.6, w=w)
        dens = nb.math('MULTIPLY', nb.math('MULTIPLY', nb.math('MULTIPLY', nb.math('MULTIPLY', sk, win), vert),
                                           nb.smooth(0.35, 0.7, nz)), 0.9)
        col = srgb('D6C4AA')
    else:   # smoke
        cxy = nb.node('ShaderNodeCombineXYZ')
        nb.link(wx, cxy.inputs[0])
        nb.link(wy, cxy.inputs[1])
        ln = nb.node('ShaderNodeVectorMath', operation='LENGTH')
        nb.link(cxy.outputs[0], ln.inputs[0])
        rad = nb.smooth(70.0, 35.0, ln.outputs['Value'])
        vert = nb.smooth(55.0, -10.0, wz)
        rise = nb.node('ShaderNodeCombineXYZ')
        nb.link(nb.math('MULTIPLY', G.outputs[0], -1.2), rise.inputs[2])
        vadd = nb.node('ShaderNodeVectorMath', operation='ADD')
        nb.link(wpos, vadd.inputs[0])
        nb.link(rise.outputs[0], vadd.inputs[1])
        nz = nb.noise(vadd.outputs[0], 0.06, 5, 0.6, w=w)
        dens = nb.math('MULTIPLY', nb.math('MULTIPLY', nb.math('MULTIPLY', rad, vert), nb.smooth(0.55, 0.8, nz)), 0.004)
        col = srgb('CFCAC2')
    dens = nb.math('MULTIPLY', dens, A_.outputs[0])
    vol = nb.node('ShaderNodeVolumePrincipled', in_Anisotropy=0.35)
    vol.inputs['Color'].default_value = col
    vol.inputs['Absorption Color'].default_value = (1.0, 1.0, 1.0, 1.0)   # 吸収は Color の残りだけ（黒にすると 1−色 ぶん余計に吸って真っ黒）
    nb.link(dens, vol.inputs['Density'])
    out = nb.node('ShaderNodeOutputMaterial')
    nb.link(vol.outputs[0], out.inputs['Volume'])
    mat.cycles.volume_step_rate = {'dome': 2.0, 'ring': 6.0, 'crack': 4.0, 'smoke': 6.0}[kind]
    return mat, dict(a=A_, g=G, R=Rv)


def solid_material(name, hexes, rough=0.9, noise_scale=3.0, bump=0.4):
    mat = bpy.data.materials.new(name)
    nb = NB(mat)
    geo_n = nb.node('ShaderNodeTexCoord')
    pos = geo_n.outputs['Object']
    nz = nb.noise(pos, noise_scale, 5, 0.6)
    col = nb.ramp(nz, [(0.3, srgb(hexes[0])), (0.7, srgb(hexes[1]))])
    oi = nb.node('ShaderNodeObjectInfo')
    col = nb.scale_rgb(col, nb.math('ADD', 0.82, nb.math('MULTIPLY', oi.outputs['Random'], 0.36)))
    bsdf = nb.node('ShaderNodeBsdfPrincipled', in_Roughness=rough)
    nb.link(col, bsdf.inputs['Base Color'])
    bp = nb.node('ShaderNodeBump', in_Strength=bump, in_Distance=0.05)
    nb.link(nb.noise(pos, noise_scale * 4, 4, 0.6), bp.inputs['Height'])
    nb.link(bp.outputs[0], bsdf.inputs['Normal'])
    out = nb.node('ShaderNodeOutputMaterial')
    nb.link(bsdf.outputs[0], out.inputs['Surface'])
    return mat


def rock_mesh(name, seed, squash=0.8):
    rng = np.random.default_rng(seed)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0)
    ob = bpy.context.active_object
    me = ob.data
    co = np.zeros(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    d = co / np.linalg.norm(co, axis=1, keepdims=True)
    k = 1 + 0.22 * np.sin(d @ rng.normal(0, 3, 3)) + 0.12 * np.sin(d @ rng.normal(0, 7, 3))
    co = co * k[:, None] * np.array([1.0, rng.uniform(0.7, 1.0), squash])
    me.vertices.foreach_set('co', co.ravel())
    me.update()
    ob.name = name
    bpy.context.scene.collection.objects.unlink(ob)
    return ob.data


def elephant_mesh():
    """アフリカゾウ（長さ 約 6.2m、肩の高さ 約 3.3m）。原点は足もとの中心、+x が頭。戻り値：(体のメッシュ, 牙のメッシュ)。
    体・頭・脚はメタボール（なめらかにつながる塊）→ メッシュ。鼻と尾は細くなる管、耳は大きく薄い板（厚み 7cm）。
    2026-12-09：重ねた楕円の形は遠くから「羊の群れ」に見えたため作り直し（大きな耳・垂れた鼻・牙・太い脚がはっきり出る形）。"""
    import bmesh
    from mathutils import Euler, Matrix
    sc = bpy.context.scene
    mb = bpy.data.metaballs.new('elm')
    mb.resolution = mb.render_resolution = 0.07
    mb.threshold = 0.6

    def ball(co, r, kind='BALL', size=None, rot=None, stiff=2.0):
        e = mb.elements.new(type=kind)
        e.co, e.radius, e.stiffness = co, r, stiff
        if size:
            e.size_x, e.size_y, e.size_z = size
        if rot is not None:
            e.rotation = Euler(rot).to_quaternion()

    ball((0.05, 0, 2.15), 1.0, 'ELLIPSOID', (1.85, 1.12, 1.05))      # 胴
    ball((-1.05, 0, 2.0), 1.0, 'ELLIPSOID', (0.95, 1.0, 1.0))         # 腰
    ball((0.95, 0, 2.3), 1.0, 'ELLIPSOID', (1.0, 1.05, 1.1))          # 肩（いちばん高い）
    ball((2.05, 0, 2.55), 1.0, 'ELLIPSOID', (0.72, 0.62, 0.82))       # 頭
    ball((2.15, 0, 3.0), 0.55, stiff=2.5)                             # 額
    for s in (-1, 1):
        for x in (1.0, -1.05):
            ball((x, 0.50 * s, 0.95), 0.62, 'CAPSULE', (0.85, 0, 0), rot=(0, math.pi / 2, 0), stiff=3.0)   # 脚
    ob = bpy.data.objects.new('elm', mb)
    sc.collection.objects.link(ob)
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.convert(target='MESH')
    body = bpy.context.active_object
    bm = bmesh.new()

    def tube(pts, rads, seg=10):
        rings = []
        for i, (p, r) in enumerate(zip(pts, rads)):
            p = Vector(p)
            d = (Vector(pts[min(i + 1, len(pts) - 1)]) - Vector(pts[max(i - 1, 0)])).normalized()
            q = Vector((0, 0, 1)).rotation_difference(d)
            rings.append([bm.verts.new(p + q @ Vector((r * math.cos(a), r * math.sin(a), 0)))
                          for a in [2 * math.pi * k / seg for k in range(seg)]])
        for r0, r1 in zip(rings, rings[1:]):
            for k in range(seg):
                bm.faces.new((r0[k], r0[(k + 1) % seg], r1[(k + 1) % seg], r1[k]))
        bm.faces.new(rings[-1][::-1])

    tube([(2.55, 0, 2.75), (2.80, 0, 2.35), (2.92, 0, 1.85), (2.98, 0, 1.35), (3.0, 0, 0.9), (3.05, 0, 0.55),
          (3.18, 0, 0.32), (3.32, 0, 0.30)], [0.36, 0.33, 0.27, 0.22, 0.18, 0.15, 0.13, 0.11])     # 鼻
    tube([(-2.0, 0, 2.45), (-2.15, 0, 1.9), (-2.2, 0, 1.3)], [0.07, 0.05, 0.04], seg=6)          # 尾
    for s in (-1, 1):                                                                          # 耳
        n, c = 18, Vector((1.62, 0.78 * s, 2.55))
        vs = []
        for k in range(n):
            a = 2 * math.pi * k / n
            x, z = 0.55 * math.cos(a), 0.85 * math.sin(a) - 0.1 * max(0, -math.sin(a))
            vs.append(bm.verts.new(c + Euler((0, 0, -0.55 * s)).to_matrix() @
                                   Vector((x, 0.02 * s + 0.10 * s * (1 - abs(math.cos(a))), z))))
        bm.faces.new(vs if s > 0 else vs[::-1])
    me = bpy.data.meshes.new('parts')
    bm.to_mesh(me)
    bm.free()
    po = bpy.data.objects.new('parts', me)
    sc.collection.objects.link(po)
    po.modifiers.new('sol', 'SOLIDIFY').thickness = 0.07
    bm = bmesh.new()

    def cyl(p0, p1, r0, r1, seg=8):
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        m = bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r0, radius2=r1, depth=d.length)
        q = Vector((0, 0, 1)).rotation_difference(d.normalized())
        bmesh.ops.transform(bm, matrix=Matrix.Translation((p0 + p1) / 2) @ q.to_matrix().to_4x4(), verts=m['verts'])

    for s in (-1, 1):                                                                          # 牙
        cyl((2.55, 0.30 * s, 2.15), (3.0, 0.38 * s, 1.70), 0.10, 0.07)
        cyl((3.0, 0.38 * s, 1.70), (3.3, 0.36 * s, 1.78), 0.07, 0.025)
    tusk = bpy.data.meshes.new('tusk')
    bm.to_mesh(tusk)
    bm.free()
    bpy.ops.object.select_all(action='DESELECT')
    po.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.convert(target='MESH')
    bpy.ops.object.join()
    em = body.data
    for p in em.polygons:
        p.use_smooth = True
    sc.collection.objects.unlink(body)
    return em, tusk


def elephant_material():
    """ゾウの肌：濃い灰褐色（日なたで灰色、影で黒っぽく）、しわ（細かい縞の凹凸）、背中に少し乾いた土ぼこり。1 頭ずつ色を少し変える。"""
    mat = bpy.data.materials.new('elephant')
    nb = NB(mat)
    pos = nb.node('ShaderNodeTexCoord').outputs['Object']
    oi = nb.node('ShaderNodeObjectInfo')
    base = nb.ramp(nb.noise(pos, 1.5, 4, 0.6), [(0.35, srgb('47423D')), (0.65, srgb('5C564E'))])   # 2026-12-10：床（7E715F〜）より はっきり濃く
    nrm = nb.node('ShaderNodeNewGeometry').outputs['Normal']
    up = nb.sep(nrm)[2]
    dust = nb.math('MULTIPLY', nb.smooth(0.55, 0.95, up), nb.noise(pos, 3.0, 3, 0.5))
    col = nb.mix(nb.math('MULTIPLY', dust, 0.30), base, srgb('8A7E6E'))
    col = nb.scale_rgb(col, nb.math('ADD', 0.85, nb.math('MULTIPLY', oi.outputs['Random'], 0.30)))
    bsdf = nb.node('ShaderNodeBsdfPrincipled', in_Roughness=0.88)
    nb.link(col, bsdf.inputs['Base Color'])
    wr = nb.node('ShaderNodeTexWave', wave_type='BANDS', bands_direction='Z')
    wr.inputs['Scale'].default_value = 9.0
    wr.inputs['Distortion'].default_value = 6.0
    wr.inputs['Detail'].default_value = 3.0
    nb.link(pos, wr.inputs['Vector'])
    bp = nb.node('ShaderNodeBump', in_Strength=0.45, in_Distance=0.03)
    nb.link(nb.math('ADD', wr.outputs['Fac'], nb.noise(pos, 12.0, 4, 0.6)), bp.inputs['Height'])
    nb.link(bp.outputs[0], bsdf.inputs['Normal'])
    out = nb.node('ShaderNodeOutputMaterial')
    nb.link(bsdf.outputs[0], out.inputs['Surface'])
    return mat


def rough_walls(geo, meta):
    """内壁を本物らしく：縦に刻まれたガリー（雨裂のような溝）・段（崩れた層の棚）・縁のぎざぎざ。
    傾きの急なところだけ（底と草原の高さは変えない → ゾウ・がれきの置き場所はそのまま）。"""
    cr = meta['crater']
    Hm = geo['Hm'].astype(np.float64)
    n0, cell = Hm.shape[0], cr['cell']
    c = (np.arange(n0) - n0 / 2 + 0.5) * cell
    X, Z = np.meshgrid(c, c)
    r, th = np.hypot(X, Z), np.arctan2(Z, X)
    gy, gx = np.gradient(Hm, cell)
    steep = np.clip((np.hypot(gx, gy) - 0.25) / 0.9, 0, 1)
    rng = np.random.default_rng(77)
    gul = np.zeros_like(Hm)
    for k, amp in ((23, 0.55), (41, 0.40), (67, 0.28), (113, 0.18)):
        ph = rng.uniform(0, 2 * np.pi, 3)
        wob = 0.35 * np.sin(r / 7.0 + ph[1]) + 0.2 * np.sin(r / 2.3 + ph[2])
        gul += amp * (1 - np.abs(np.sin(k * th / 2 + wob + ph[0]))) ** 2       # 尖った溝
    step = 0.45 * np.sin(Hm / 1.6 + 1.3 * np.sin(th * 5)) ** 3                    # 段
    rim = np.exp(-((r - cr['Rr']) / 2.2) ** 2)
    jag = sum(a * np.sin(k * th + rng.uniform(0, 6.3)) for k, a in ((9, 0.35), (17, 0.25), (31, 0.18), (53, 0.12)))
    Hm2 = Hm - 1.6 * steep * gul + steep * step + rim * (0.5 + jag)
    geo['Hm'] = Hm2.astype(geo['Hm'].dtype)


def build(sc, geo, meta):
    cr = meta['crater']
    rough_walls(geo, meta)
    terr = grid_mesh('terrain', geo['Hm'], cr['cell'])
    gmat, gval = ground_material(geo, meta)
    terr.data.materials.append(gmat)
    V = dict(ground=gval)
    # 体積
    vols = {}
    for kind, loc, size in (('dome', (0, 0, 6), 1.0), ('ring', (0, 0, 35), 1.0), ('crack', (0, 0, 2), 1.0),
                            ('smoke', (0, 0, 15), 1.0)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0) if kind == 'dome' else \
            bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=1.0, depth=1.0)
        ob = bpy.context.active_object
        ob.name = 'vol_' + kind
        m, vv = volume_material('vol_' + kind, kind, geo, meta)
        ob.data.materials.append(m)
        ob.visible_shadow = kind == 'dome'          # 薄い煙・輪は影を落とさない（大きな暗い円になる）
        vols[kind] = ob
        V[kind] = vv
    vols['crack'].scale = (210, 210, 6)
    vols['crack'].location = (0, 0, 2)
    vols['smoke'].scale = (75, 75, 70)
    vols['smoke'].location = (0, 0, 15)
    # かたまり
    mats = [solid_material('soil', ('3F3328', '6B5A48')), solid_material('rock', ('5E5A55', '8E8981'), rough=0.8),
            solid_material('turf', ('3A4730', '55623F')), solid_material('clay', ('6E604F', '94846E'))]
    meshes = [[rock_mesh('ch%d_%d' % (k, j), 10 * k + j, squash=0.45 if k == 2 else 0.8) for j in range(3)] for k in range(4)]
    for k in range(4):
        for m in meshes[k]:
            m.materials.append(mats[k])
    col = bpy.data.collections.new('chunks')
    sc.collection.children.link(col)
    chunks = []
    for j in range(len(geo['T0'])):
        k = int(geo['kind'][j])
        ob = bpy.data.objects.new('chunk%03d' % j, meshes[k][j % 3])
        s = float(geo['size'][j])
        ob.scale = (s, s, s * float(geo['aspect'][j]))
        col.objects.link(ob)
        chunks.append(ob)
    # ゾウ
    em, tm = elephant_mesh()
    em.materials.append(elephant_material())
    tm.materials.append(solid_material('ivory', ('A99F8A', 'BDB39E'), rough=0.6, noise_scale=4.0, bump=0.1))
    ecol = bpy.data.collections.new('elephants')
    sc.collection.children.link(ecol)
    rng = np.random.default_rng(250)
    els = []
    for j, (x, z, y, lf, kind, s) in enumerate(geo['el']):
        ob = bpy.data.objects.new('el%03d' % j, em)
        tk = bpy.data.objects.new('tk%03d' % j, tm)
        tk.parent = ob
        ecol.objects.link(tk)
        p = B((x, y, z))
        th = math.atan2(p.y, p.x)
        # 群れらしく：だいたい同じ向き（±40°）、ところどころ家族が向き合う。輪の並びは少しずらしてくずす
        yaw = 0.6 + rng.normal(0, 0.55) if rng.random() > 0.15 else rng.uniform(0, 2 * math.pi)
        p = p + Vector((rng.normal(0, 0.6), rng.normal(0, 0.6), 0.0))
        ob.rotation_euler = (0, 0, yaw)
        ob.scale = (s * 6.2 / 6.3,) * 3
        ob.location = p
        ecol.objects.link(ob)
        els.append((ob, p, float(lf), s * 6.2 / 6.3))
    scatter_rubble(sc, geo, meta)
    return V, vols, chunks, els


def scatter_rubble(sc, geo, meta, n=2600):
    """吹き飛んで落ちた岩・土のかたまり（動かない）：放出物の上（縁の近くほど多く・大きい）と、クレーターの底に少し。
    大きさはべき分布（0.25〜2.4m）。12 種の岩の形を使い回す（インスタンス）。"""
    cr = meta['crater']
    Hm, ej, bowl = geo['Hm'], geo['ej'], geo['bowl']
    n0, cell = Hm.shape[0], cr['cell']
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[0:n0, 0:n0]
    c = lambda i: (i - n0 / 2 + 0.5) * cell
    r = np.hypot(c(xx), c(yy))
    rim = np.exp(-((r - cr['Rr'] * 1.05) / (cr['Rr'] * 0.35)) ** 2)
    w = ej * (1 - bowl) * (0.35 + rim) + 0.08 * bowl
    w = (w / w.sum()).ravel()
    idx = rng.choice(w.size, n, p=w)
    iy, ix = np.divmod(idx, n0)
    mats = [solid_material('rub_rock', ('5A554F', '8C867D'), rough=0.85), solid_material('rub_soil', ('4A3D31', '75644F'))]
    meshes = [rock_mesh('rub%d' % k, 900 + k, squash=rng.uniform(0.45, 0.85)) for k in range(12)]
    for k, m in enumerate(meshes):
        m.materials.append(mats[k % 2])
    col = bpy.data.collections.new('rubble')
    sc.collection.children.link(col)
    u = rng.random(n)
    size = 0.25 * (1 - u * (1 - (0.25 / 2.4) ** 1.6)) ** (-1 / 1.6)        # べき分布（小さいものが多い）
    size *= 1 + 0.6 * rim.ravel()[idx]
    for j in range(n):
        x, y = c(ix[j] + rng.uniform(-0.5, 0.5)), -c(iy[j] + rng.uniform(-0.5, 0.5))
        z = float(Hm[iy[j], ix[j]])
        ob = bpy.data.objects.new('rub%04d' % j, meshes[j % 12])
        sz = float(size[j])
        ob.scale = (sz, sz * rng.uniform(0.7, 1.1), sz * rng.uniform(0.5, 0.9))
        ob.rotation_euler = tuple(rng.uniform(0, 2 * math.pi, 3))
        ob.location = (x, y, z - 0.25 * sz)
        col.objects.link(ob)


def keyframe(sc, geo, meta, chunks, els, frames):
    """かたまり（放物線・回転）とゾウ（上から降りて足もとでつぶれて戻る）をキーフレームに（動きのぶれが効く）。"""
    launch = meta['launch']
    P0, Vv, T0, g = geo['P0'], geo['V'], geo['T0'], 0.11
    tl = geo['t_land']
    rng = np.random.default_rng(5)
    spin = rng.uniform(0.04, 0.22, (len(T0), 3)) * rng.choice([-1, 1], (len(T0), 3))
    f0, f1 = frames[0] - 1, frames[-1] + 1
    for j, ob in enumerate(chunks):
        for fa in range(f0, f1 + 1):
            t = fa - launch
            tau = max(t - T0[j], 0.0)
            p = P0[j] + Vv[j] * tau
            p = (p[0], max(p[1] - 0.5 * g * tau * tau, 0.0), p[2])
            ob.location = B(p)
            ob.rotation_euler = tuple(spin[j] * tau)
            vis = (t > T0[j]) and (t < tl[j])
            ob.hide_render = not vis
            ob.keyframe_insert('location', frame=fa)
            ob.keyframe_insert('rotation_euler', frame=fa)
            ob.keyframe_insert('hide_render', frame=fa)
    drop = meta['drop']
    for ob, p, lf, s in els:
        for fa in range(max(f0, int(lf) - 2), min(f1, int(lf) + drop + 4) + 1):
            k = fa - lf
            q = (k + 1) / float(drop)
            if q < 1:
                hgt = 22.0 * (1 - max(q, 0.0) ** 2)
                sq = 1.0
            else:
                hgt = 0.0
                kk = k - (drop - 1)
                sq = 1.0 - 0.04 * math.exp(-kk / 1.5) if kk >= 0 else 1.0
            ob.location = (p.x, p.y, p.z + hgt)
            ob.scale = (s / math.sqrt(sq), s / math.sqrt(sq), s * sq)
            ob.hide_render = k < 0
            ob.keyframe_insert('location', frame=fa)
            ob.keyframe_insert('scale', frame=fa)
            ob.keyframe_insert('hide_render', frame=fa)
            for c in ob.children:                       # 牙（子）は親の hide_render を受け継がない → 同じキーを打つ
                c.hide_render = k < 0
                c.keyframe_insert('hide_render', frame=fa)
        ob.hide_render = True
        ob.keyframe_insert('hide_render', frame=f0 - 1)
        for c in ob.children:
            c.hide_render = True
            c.keyframe_insert('hide_render', frame=f0 - 1)
    for ob in chunks + [e[0] for e in els] + [c for e in els for c in e[0].children]:
        if ob.animation_data and ob.animation_data.action:
            for fc in ob.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = 'LINEAR' if fc.data_path != 'hide_render' else 'CONSTANT'


def world_and_light(sc, meta):
    sun = np.array(meta['sun'], float)
    d = B(sun).normalized()
    # 高さだけ SUN_EL へ（これまでの 36° だとクレーターの中の半分とゾウが縁の影に入って暗く沈む）
    h = Vector((d.x, d.y, 0)).normalized()
    el = math.radians(SUN_EL)
    d = Vector((h.x * math.cos(el), h.y * math.cos(el), math.sin(el)))
    wd = bpy.data.worlds.new('sky')
    sc.world = wd
    nb = NB(wd)
    # 空：これまでの絵の空の色（地平 B5DAF3 → 天頂 2468AE）。カメラに見える空はそのまま、まわりを照らす光は AMB 倍
    tc = nb.node('ShaderNodeTexCoord')
    z = nb.sep(tc.outputs['Generated'])[2]
    sky = nb.ramp(nb.math('POWER', nb.math('MAXIMUM', z, 0.0), 0.6),
                  [(0.0, srgb('C4E0F2')), (0.08, srgb('B5DAF3')), (0.45, srgb('5C97CC')), (1.0, srgb('2468AE'))])
    lp = nb.node('ShaderNodeLightPath')
    k = nb.math('ADD', AMB, nb.math('MULTIPLY', lp.outputs['Is Camera Ray'], 1.0 - AMB))
    bg = nb.node('ShaderNodeBackground')
    nb.link(sky, bg.inputs['Color'])
    nb.link(k, bg.inputs['Strength'])
    out = nb.node('ShaderNodeOutputWorld')
    nb.link(bg.outputs[0], out.inputs['Surface'])
    ld = bpy.data.lights.new('sun', 'SUN')
    ld.energy = SUN_E
    ld.angle = math.radians(3.0)                 # 影のふちを少しやわらかく（固い青黒い影が浮いて見えた）
    ld.color = (1.0, 0.975, 0.94)
    lo = bpy.data.objects.new('sun', ld)
    sc.collection.objects.link(lo)
    lo.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()


def setup_render(sc, o):
    sc.render.engine = 'CYCLES'
    cy = sc.cycles
    cy.device = 'CPU'
    cy.samples = o['spp']
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.03
    cy.use_denoising = True
    cy.denoiser = 'OPENIMAGEDENOISE'
    cy.max_bounces = 4
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 1
    cy.transmission_bounces = 0
    cy.volume_bounces = 1                       # 0 だと体積は光を散らさない（吸うだけで黒くなる）
    cy.transparent_max_bounces = 8              # 体積の箱の面を何枚も抜ける光線（少ないと黒い線が出る）
    cy.volume_step_rate = 2.0
    cy.volume_max_steps = 128
    cy.use_light_tree = True
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
    sc.render.resolution_percentage = o['scale']
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.5
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '16'
    sc.render.image_settings.color_mode = 'RGB'
    sc.view_settings.view_transform = o['view']
    if o['view'] == 'AgX':
        sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.view_settings.exposure = float(o['exposure'])
    sc.render.threads_mode = 'AUTO'


def set_frame(sc, cam, V, vols, fr, enabled=('dome', 'ring', 'crack', 'smoke')):
    sc.frame_set(fr['f'])
    eye, tgt = B(fr['eye']), B(fr['tgt'])
    cam.location = eye
    cam.rotation_euler = (tgt - eye).to_track_quat('-Z', 'Y').to_euler()
    cam.data.sensor_fit = 'VERTICAL'
    cam.data.angle_y = math.radians(fr['fov'])
    g = float(fr['g'])
    V['ground']['g'].outputs[0].default_value = g
    V['ground']['sweep'].outputs[0].default_value = float(fr['sweep'])
    for k in ('dome', 'ring', 'crack', 'smoke'):
        vols[k].hide_render = False
        V[k]['g'].outputs[0].default_value = g
    Rd = float(fr['dome'])
    vols['dome'].scale = (Rd * 1.15, Rd * 1.15, Rd * 1.05)
    vols['dome'].location = (0, 0, 2.0 + 0.22 * g)
    V['dome']['a'].outputs[0].default_value = float(fr['dome_a'])
    vols['dome'].hide_render = fr['dome_a'] < 0.01
    Rr = float(fr['ring'])
    vols['ring'].scale = (Rr * 1.5 + 60, Rr * 1.5 + 60, 70)
    vols['ring'].location = (0, 0, 35)
    V['ring']['R'].outputs[0].default_value = Rr
    V['ring']['a'].outputs[0].default_value = float(fr['ring_a'])
    vols['ring'].hide_render = fr['ring_a'] < 0.01
    V['crack']['a'].outputs[0].default_value = 1.0
    V['smoke']['a'].outputs[0].default_value = float(fr['smoke_a'])
    vols['smoke'].hide_render = fr['smoke_a'] < 0.01
    for k in vols:
        if k not in enabled:
            vols[k].hide_render = True


def main():
    o = args()
    meta = json.load(open(os.path.join(DATA, 'frames.json')))
    geo = dict(np.load(os.path.join(DATA, 'geo.npz')))
    sc = reset()
    setup_render(sc, o)
    world_and_light(sc, meta)
    V, vols, chunks, els = build(sc, geo, meta)
    frames = meta['frames']
    if o['frames']:
        a, b = map(int, o['frames'].split('-'))
        frames = [f for f in frames if a <= f['f'] <= b]
    if o['only']:
        want = set(int(x) for x in o['only'].split(','))
        frames = [f for f in frames if f['f'] in want]
    keyframe(sc, geo, meta, chunks, els, [f['f'] for f in meta['frames']])
    cd = bpy.data.cameras.new('cam')
    cd.clip_start, cd.clip_end = 1.0, 30000.0
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    os.makedirs(o['out'], exist_ok=True)
    if o['save']:
        set_frame(sc, cam, V, vols, frames[0], o['vols'].split(','))
        bpy.ops.wm.save_as_mainfile(filepath=o['save'])
    import time
    hold = [bpy.data.objects['terrain']] + [e[0] for e in els] + [c for e in els for c in e[0].children]
    for fr in frames:
        path = os.path.join(o['out'], '%05d.png' % fr['f'])
        if os.path.exists(path) and not o['only']:
            continue
        t = time.time()
        set_frame(sc, cam, V, vols, fr, o['vols'].split(','))
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        # かたまりだけの層（RGBA）：地面とゾウは holdout（前後関係だけ効く）。ビートのコードが砂煙の上に重ねる
        cpath = os.path.join(o['out'] + '_chunks', '%05d.png' % fr['f'])
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        tt = fr['f'] - meta['launch']
        if not np.any((geo['T0'] < tt) & (tt < geo['t_land'])):
            print('PLATE %d %s %.1fs' % (fr['f'], fr['shot'], time.time() - t), flush=True)
            continue
        sc.cycles.samples, sc.cycles.use_denoising = 4, False
        for ob in hold:
            ob.is_holdout = True
        sc.render.film_transparent = True
        sc.render.image_settings.color_mode = 'RGBA'
        sc.render.filepath = cpath
        bpy.ops.render.render(write_still=True)
        for ob in hold:
            ob.is_holdout = False
        sc.render.film_transparent = False
        sc.render.image_settings.color_mode = 'RGB'
        sc.cycles.samples, sc.cycles.use_denoising = o['spp'], True
        print('PLATE %d %s %.1fs' % (fr['f'], fr['shot'], time.time() - t), flush=True)


if __name__ == '__main__':
    main()
