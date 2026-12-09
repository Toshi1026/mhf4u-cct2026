"""案C C07 の最後〜C10 のズーム（k ＜ 66）の地球を Blender（Cycles）で描く → exports/v3/blender/earth/plates/NNNNN.png

  blender -b -noaudio --python tools/v3/blender/earth_scene.py -- [--frames 489-670] [--only 500,560] [--scale 100] [--spp 16]

カメラは export_earth.py の cams.json（_space の 1 本のカメラをそのまま：km、地球の中心が原点、z＝北極）。
地表：Natural Earth I（陰影つき・色を空中写真に寄せたもの）＋ 国土地理院のシームレス空中写真（日本 z7・四国 z10・土佐湾 z12）。
海：深い紺の水（日の光のつや）。四国・土佐湾の段では、海岸から 6km ほどは写真の海の色（濁り・浅い所）をうすく。
大気：地球の縁の青い光（日の当たる側）と、斜めに見る地表のかすみ。宇宙：星（世界に固定）と左上の太陽（点滅しない）。
悪役・テロップ・ぶれ・地図の仕上げ・出典は、これまでのビートのコード（c07〜c10）が上に重ねる（_space.earth の板の差し替え）。
"""
import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
E = os.path.join(ROOT, 'exports', 'v3', 'blender', 'earth')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crater_scene import NB, srgb  # noqa: E402  ノードの小道具だけ使う（crater_scene の main は __name__ で止まる）

LEVELS = ('japan', 'shikoku', 'tosa')
SEA_PHOTO = {'japan': 0.0, 'shikoku': 0.85, 'tosa': 0.85}
OCEAN = srgb('0B2138')
SUN_E = 4.0
ATM = srgb('6FA8FF')


def args():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = dict(frames=None, spp=16, scale=100, only=None, out=os.path.join(E, 'plates'), exposure='0')
    for i in range(0, len(a), 2):
        o[a[i].lstrip('-')] = a[i + 1]
    o['spp'], o['scale'] = int(o['spp']), int(o['scale'])
    return o


def light_dir(meta):
    """地球を照らす光の向き（世界に固定）。画面の太陽（左上）は飾りで、光は C09 のカメラの左うしろ上から
    （これまでの絵と同じく、見えている側の日本が昼に見えるように）。"""
    c = next(c for c in meta['cams'] if c['k'] == meta['k09'])
    F, R, U = Vector(c['F']), Vector(c['R']), Vector(c['U'])
    return (-0.55 * F + 0.65 * U - 0.50 * R).normalized()


def load(name, data=False):
    img = bpy.data.images.load(os.path.join(E, name))
    if data:
        img.colorspace_settings.name = 'Non-Color'
    return img


def earth_material(meta):
    mat = bpy.data.materials.new('earth')
    nb = NB(mat)
    geo = nb.node('ShaderNodeNewGeometry')
    nrm = nb.node('ShaderNodeVectorMath', operation='NORMALIZE')
    nb.link(geo.outputs['Position'], nrm.inputs[0])
    x, y, z = nb.sep(nrm.outputs[0])
    lat = nb.math('ARCSINE', z)
    lon = nb.math('ARCTAN2', y, x)
    # 正距円筒（Natural Earth）
    uv0 = nb.node('ShaderNodeCombineXYZ')
    nb.link(nb.math('ADD', nb.math('DIVIDE', lon, 2 * math.pi), 0.5), uv0.inputs[0])
    nb.link(nb.math('ADD', nb.math('DIVIDE', lat, math.pi), 0.5), uv0.inputs[1])
    base_c = nb.image(load('tex_base.png'), uv0.outputs[0])
    land = nb.sep(nb.image(load('tex_baseland.png', True), uv0.outputs[0]))[0]
    landcol = base_c
    seacol = OCEAN
    # Web メルカトル：X＝(経度+180)/360·2^z、Y＝(1 − ln(tan φ + sec φ)/π)/2·2^z
    lon_d = nb.math('DIVIDE', lon, math.pi / 180.0)
    merc = nb.math('LOGARITHM', nb.math('ADD', nb.math('TANGENT', lat), nb.math('DIVIDE', 1.0, nb.math('COSINE', lat))),
                   math.e)
    for name in LEVELS:
        m = json.load(open(os.path.join(E, 'mosaic_%s.json' % name)))
        n = 2.0 ** m['z']
        X = nb.math('MULTIPLY', nb.math('DIVIDE', nb.math('ADD', lon_d, 180.0), 360.0), n)
        Y = nb.math('MULTIPLY', nb.math('MULTIPLY', nb.math('SUBTRACT', 1.0, nb.math('DIVIDE', merc, math.pi)), 0.5), n)
        u = nb.math('DIVIDE', nb.math('SUBTRACT', X, m['tx0']), m['tx1'] - m['tx0'])
        v = nb.math('SUBTRACT', 1.0, nb.math('DIVIDE', nb.math('SUBTRACT', Y, m['ty0']), m['ty1'] - m['ty0']))
        uv = nb.node('ShaderNodeCombineXYZ')
        nb.link(u, uv.inputs[0])
        nb.link(v, uv.inputs[1])
        b = nb.math('MULTIPLY', nb.math('MULTIPLY', nb.smooth(0.0, 0.03, u), nb.smooth(1.0, 0.97, u)),
                    nb.math('MULTIPLY', nb.smooth(0.0, 0.03, v), nb.smooth(1.0, 0.97, v)))
        tex = nb.node('ShaderNodeTexImage')
        tex.image = load('tex_%s.png' % name)
        tex.interpolation = 'Cubic' if name == 'tosa' else 'Linear'
        tex.extension = 'CLIP'
        nb.link(uv.outputs[0], tex.inputs['Vector'])
        A = nb.math('MULTIPLY', tex.outputs['Alpha'], b)
        near = nb.math('MULTIPLY', nb.sep(nb.image(load('tex_%s_near.png' % name, True), uv.outputs[0]))[0], b)
        land = nb.math('ADD', nb.math('MULTIPLY', land, nb.math('SUBTRACT', 1.0, near)), nb.math('MULTIPLY', tex.outputs['Alpha'], near))
        landcol = nb.mix(A, landcol, tex.outputs['Color'])
        if SEA_PHOTO[name] > 0:
            S = nb.math('MULTIPLY', nb.math('MULTIPLY', nb.sep(nb.image(load('tex_%s_sea.png' % name, True), uv.outputs[0]))[0], b),
                        SEA_PHOTO[name])
            seacol = nb.mix(S, seacol, tex.outputs['Color'])
    land = nb.math('MINIMUM', nb.math('MAXIMUM', land, 0.0), 1.0)
    col = nb.mix(land, seacol, landcol)
    bsdf = nb.node('ShaderNodeBsdfPrincipled')
    nb.link(col, bsdf.inputs['Base Color'])
    rough = nb.node('ShaderNodeMapRange')
    rough.inputs['To Min'].default_value, rough.inputs['To Max'].default_value = 0.55, 0.95
    nb.link(land, rough.inputs['Value'])
    nb.link(rough.outputs[0], bsdf.inputs['Roughness'])
    bsdf.inputs['Specular IOR Level'].default_value = 0.22          # 海のつやは弱く（太陽の照り返しで白く光らせない）
    # 斜めに見る所の大気のかすみ（日の当たる側だけ）
    lw = nb.node('ShaderNodeLayerWeight', in_Blend=0.5)
    sd = nb.node('ShaderNodeVectorMath', operation='DOT_PRODUCT')
    nb.link(nrm.outputs[0], sd.inputs[0])
    sd.inputs[1].default_value = tuple(light_dir(meta))
    lit = nb.smooth(-0.15, 0.35, sd.outputs['Value'])
    haze = nb.math('MULTIPLY', nb.math('POWER', lw.outputs['Facing'], 2.2), lit)
    em = nb.node('ShaderNodeEmission')
    em.inputs['Color'].default_value = ATM
    nb.link(nb.math('MULTIPLY', haze, 0.55), em.inputs['Strength'])
    add = nb.node('ShaderNodeAddShader')
    nb.link(bsdf.outputs[0], add.inputs[0])
    nb.link(em.outputs[0], add.inputs[1])
    out = nb.node('ShaderNodeOutputMaterial')
    nb.link(add.outputs[0], out.inputs['Surface'])
    mat.cycles.emission_sampling = 'NONE'
    return mat


def atmosphere_material(meta):
    """地球の縁の外の薄い青い層（日の当たる側）。光源にはしない。"""
    mat = bpy.data.materials.new('atm')
    nb = NB(mat)
    geo = nb.node('ShaderNodeNewGeometry')
    nrm = nb.node('ShaderNodeVectorMath', operation='NORMALIZE')
    nb.link(geo.outputs['Position'], nrm.inputs[0])
    sd = nb.node('ShaderNodeVectorMath', operation='DOT_PRODUCT')
    nb.link(nrm.outputs[0], sd.inputs[0])
    sd.inputs[1].default_value = tuple(light_dir(meta))
    lit = nb.smooth(-0.25, 0.30, sd.outputs['Value'])
    lw = nb.node('ShaderNodeLayerWeight', in_Blend=0.5)
    rim = nb.math('POWER', lw.outputs['Facing'], 3.0)
    em = nb.node('ShaderNodeEmission')
    em.inputs['Color'].default_value = ATM
    nb.link(nb.math('MULTIPLY', nb.math('MULTIPLY', rim, lit), 1.6), em.inputs['Strength'])
    tr = nb.node('ShaderNodeBsdfTransparent')
    add = nb.node('ShaderNodeAddShader')
    nb.link(tr.outputs[0], add.inputs[0])
    nb.link(em.outputs[0], add.inputs[1])
    out = nb.node('ShaderNodeOutputMaterial')
    nb.link(add.outputs[0], out.inputs['Surface'])
    mat.cycles.emission_sampling = 'NONE'
    mat.blend_method = 'BLEND'
    return mat


def world(sc, meta):
    wd = bpy.data.worlds.new('space')
    sc.world = wd
    nb = NB(wd)
    tc = nb.node('ShaderNodeTexCoord')
    d = tc.outputs['Generated']
    vor = nb.node('ShaderNodeTexVoronoi', in_Scale=260.0)
    vor.voronoi_dimensions = '3D'
    nb.link(d, vor.inputs['Vector'])
    star = nb.smooth(0.045, 0.0, vor.outputs['Distance'])
    bright = nb.math('POWER', nb.sep(vor.outputs['Color'])[0], 6.0)
    stars = nb.math('MULTIPLY', nb.math('MULTIPLY', star, bright), 0.9)
    sd = nb.node('ShaderNodeVectorMath', operation='DOT_PRODUCT')
    nb.link(d, sd.inputs[0])
    sd.inputs[1].default_value = tuple(Vector(meta['sun']).normalized())
    disc = nb.smooth(0.99993, 0.99997, sd.outputs['Value'])
    glow = nb.math('MULTIPLY', nb.math('POWER', nb.math('MAXIMUM', sd.outputs['Value'], 0.0), 900.0), 0.35)
    v = stars                                    # 太陽の円盤とにじみは画面の上で（_space の板の差し替えで、これまでと同じ形）
    lp = nb.node('ShaderNodeLightPath')
    v = nb.math('MULTIPLY', v, lp.outputs['Is Camera Ray'])
    bg = nb.node('ShaderNodeBackground')
    bg.inputs['Color'].default_value = (1.0, 0.98, 0.95, 1.0)
    nb.link(v, bg.inputs['Strength'])
    out = nb.node('ShaderNodeOutputWorld')
    nb.link(bg.outputs[0], out.inputs['Surface'])


def build(sc, meta):
    RE = meta['RE']
    bpy.ops.mesh.primitive_uv_sphere_add(segments=512, ring_count=256, radius=RE)
    e = bpy.context.active_object
    e.name = 'earth'
    for p in e.data.polygons:
        p.use_smooth = True
    e.data.materials.append(earth_material(meta))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=256, ring_count=128, radius=RE + 90.0)
    a = bpy.context.active_object
    a.name = 'atm'
    for p in a.data.polygons:
        p.use_smooth = True
    a.data.materials.append(atmosphere_material(meta))
    a.visible_shadow = False
    world(sc, meta)
    ld = bpy.data.lights.new('sun', 'SUN')
    # 日本の所で「色 × 1」になる強さ（Cycles：色 × 強さ × cos / π）
    la, lo = meta['target_ll']
    nj = Vector((math.cos(math.radians(la)) * math.cos(math.radians(lo)), math.cos(math.radians(la)) * math.sin(math.radians(lo)),
                 math.sin(math.radians(la))))
    ld.energy = math.pi / max(nj.dot(light_dir(meta)), 0.3) * 0.92
    ld.angle = math.radians(0.53)
    lo = bpy.data.objects.new('sun', ld)
    sc.collection.objects.link(lo)
    lo.rotation_euler = (-light_dir(meta)).to_track_quat('-Z', 'Y').to_euler()


def set_cam(cam, c):
    F, R, U = Vector(c['F']), Vector(c['R']), Vector(c['U'])
    M3 = Matrix((R, U, -F)).transposed()
    cam.matrix_world = Matrix.Translation(Vector(c['C'])) @ M3.to_4x4()
    cam.data.sensor_fit = 'VERTICAL'
    cam.data.sensor_height = 36.0
    cam.data.lens = 36.0 * c['fpx'] / 1920.0
    cam.data.shift_x = -(c['px'] - 540.0) / 1920.0
    cam.data.shift_y = (c['py'] - 960.0) / 1920.0


def main():
    o = args()
    meta = json.load(open(os.path.join(E, 'cams.json')))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    cy = sc.cycles
    cy.device = 'CPU'
    cy.samples = o['spp']
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    cy.max_bounces = 3
    cy.transparent_max_bounces = 4
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
    sc.render.resolution_percentage = o['scale']
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '16'
    sc.render.image_settings.color_mode = 'RGB'
    sc.view_settings.view_transform = 'Standard'              # 写真の色をそのまま（AgX は緑を白っぽく寄せる）
    sc.view_settings.exposure = float(o['exposure'])
    build(sc, meta)
    cd = bpy.data.cameras.new('cam')
    cd.clip_start, cd.clip_end = 5.0, 60000.0
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cams = meta['cams']
    if o['frames']:
        a, b = map(int, o['frames'].split('-'))
        cams = [c for c in cams if a <= c['f'] <= b]
    if o['only']:
        want = set(int(x) for x in o['only'].split(','))
        cams = [c for c in cams if c['f'] in want]
    os.makedirs(o['out'], exist_ok=True)
    import time
    for c in cams:
        path = os.path.join(o['out'], '%05d.png' % c['f'])
        if os.path.exists(path) and not o['only']:
            continue
        t = time.time()
        set_cam(cam, c)
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print('PLATE %d k=%d %.1fs' % (c['f'], c['k'], time.time() - t), flush=True)


if __name__ == '__main__':
    main()
