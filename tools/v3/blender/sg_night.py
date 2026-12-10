"""サイネージ カット 6（建物の昼 → 夜）：灯りごとの光を Blender で描く（光の「素」の画像）。

  blender -b -noaudio --python tools/v3/blender/sg_night.py -- [--only bulbs0,sign] [--scale 100] [--spp 128]

昼の写真の奥行き（sg_night_prep.py）から建物の面（壁・軒・ひさし・トラック）を立て、写真の色を拡散面の色にする。
面の色は一様な灰色にして、灯り（軒の電球 21 個を 7 組・屋根の下の灯り・入口の光）を 1 組ずつ点けたときの
「光の当たり方」（壁・ひさしの裏・地面・トラックへの回り込み、影、距離による減り方）を描き、線形の光のまま
exports/v3/blender/sg/night/basis_<組>.exr（と .npy）へ書き出す。写真の色・看板のうしろの光・窓・電球の点は
build_sg（DayToNightBL）で元の解像度で足す。
カメラは写真を撮ったカメラそのもの（シフトなし・写真全体）。カットのごくゆっくりの寄りは画面上の拡大と同じ
（カメラが動かないので視差はない）なので、build_sg 側で「素」を時間で足し合わせたあとに切り出す。
光は足し算なので、強さ・色・点く順番は、描き直さずに build_sg 側で決められる。
"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sg_scene as SS  # noqa: E402

N = os.path.join(SS.E, 'night')
WARM = (1.0, 0.70, 0.40)              # 電球色（約 2700K）
WARM_W = (1.0, 0.86, 0.66)            # 看板・窓（やや白い電球色）
STORE = (0.92, 0.97, 1.0)             # コンビニの入口（白い光）
N_GROUP = 7
GREY = 0.5                            # 光の当たり方を描くときの面の色（build_sg で割り戻す）


def args():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = dict(only=None, scale=50, spp=64)
    for i in range(0, len(a), 2):
        o[a[i].lstrip('-')] = a[i + 1]
    o['scale'], o['spp'] = int(o['scale']), int(o['spp'])
    return o


def mask_image(name):
    img = bpy.data.images.load(os.path.join(N, name))
    img.colorspace_settings.name = 'Non-Color'
    return img


def unproject(J, z, x, y, dz=0.0):
    """写真の px (x, y) を、その所の距離 z（m）から dz だけ手前の 3D の点へ。"""
    h, w = z.shape
    zz = float(np.median(z[max(0, int(y) - 3):int(y) + 4, max(0, int(x) - 3):int(x) + 4])) - dz
    f = J['f_px']
    return ((x - w / 2) / f * zz, -(y - h / 2) / f * zz, -zz)


def exr_to_npy(path):
    """EXR → .npy（float16、上が 0 行目、RGB）。venv の OpenCV は EXR を読めないため。"""
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    np.save(path[:-4] + '.npy', px.reshape(h, w, 4)[::-1, :, :3].astype(np.float16))
    bpy.data.images.remove(img)


def main():
    o = args()
    if o.get('convert'):
        import glob
        for p in sorted(glob.glob(os.path.join(N, 'basis_*.exr'))):
            exr_to_npy(p)
        return
    J = json.load(open(os.path.join(N, 'lights.json')))
    w, h = J['w'], J['h']
    S = dict(depth='night/depth.npy', tex='night/tex_day.png', w=w, h=h, f_px=J['f_px'], subj=J['subj'], far=J['far'],
             x=1320 / w, y0=900 / h, y1=900 / h)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    cy = sc.cycles
    cy.device = 'CPU'
    cy.samples = o['spp']
    cy.use_denoising = True
    cy.max_bounces = 3
    cy.diffuse_bounces = 1
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = o['scale']
    sc.render.use_persistent_data = True
    sc.view_settings.view_transform = 'Standard'
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '16'
    sc.render.image_settings.exr_codec = 'ZIP'
    sc.world = bpy.data.worlds.new('w')
    sc.world.color = (0, 0, 0)
    ob = SS.build_mesh(S)
    ob.data.shade_smooth()
    z = SS.depth_m(S)
    # 材質：一様な灰色（GREY）の拡散面。写真の色は掛けない＝ここで描くのは「その所にどれだけ光が当たるか」だけ
    # （光の当たり方はなめらかなので半分の解像度で足りる。写真の細かい質感は build_sg で元の解像度のまま掛ける）
    mat = ob.data.materials[0]
    nt = mat.node_tree
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    df = nt.nodes.new('ShaderNodeBsdfDiffuse')
    df.inputs['Color'].default_value = (GREY, GREY, GREY, 1)
    nt.links.new(df.outputs[0], out.inputs['Surface'])
    mat.cycles.emission_sampling = 'NONE'
    # 灯り
    groups = {}

    def point(name, pos, power, color, radius, grp, core=0.0):
        ld = bpy.data.lights.new(name, 'POINT')
        ld.energy, ld.color, ld.shadow_soft_size = power, color, radius
        lo = bpy.data.objects.new(name, ld)
        lo.location = pos
        sc.collection.objects.link(lo)
        groups.setdefault(grp, []).append(lo)
        if core > 0 and False:                         # 電球そのもの（光る点）は build_sg で描く
            bpy.ops.mesh.primitive_uv_sphere_add(radius=core, location=pos, segments=12, ring_count=8)
            b = bpy.context.active_object
            m = bpy.data.materials.new(name + 'm')
            m.use_nodes = True
            m.node_tree.nodes.clear()
            e = m.node_tree.nodes.new('ShaderNodeEmission')
            e.inputs['Color'].default_value = (*color, 1)
            e.inputs['Strength'].default_value = 30.0
            oo = m.node_tree.nodes.new('ShaderNodeOutputMaterial')
            m.node_tree.links.new(e.outputs[0], oo.inputs['Surface'])
            b.data.materials.append(m)
            b.visible_shadow = False
            groups[grp].append(b)

    nb = len(J['bulbs'])
    for i, (x, y) in enumerate(J['bulbs']):
        point('bulb%d' % i, unproject(J, z, x, y, 0.15), 6.0, WARM, 0.02, 'bulbs%d' % (i * N_GROUP // nb), core=0.03)
    for i, (x, y) in enumerate(J['eaves']):
        point('eave%d' % i, unproject(J, z, x, y, 0.5), 40.0, WARM, 0.15, 'eaves')
    ex, ey = J['entrance']
    pe = unproject(J, z, ex, ey - 60, 1.2)      # ひさしの下の、面より手前（写真の面は 1 枚の膜なので、うしろに置くと隠れる）
    ad = bpy.data.lights.new('entrance', 'AREA')
    ad.shape, ad.size, ad.size_y, ad.energy, ad.color = 'RECTANGLE', 3.5, 1.5, 2500.0, STORE
    ae = bpy.data.objects.new('entrance', ad)
    ae.location = pe
    ae.rotation_euler = (math.radians(-60), 0, 0)          # 下向き＋奥へ（壁の下・地面・トラック）。光は面の -Z へ出る
    sc.collection.objects.link(ae)
    groups['entrance'] = [ae]
    lights = [x for g in groups.values() for x in g]
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.sensor_width = 36.0
    cam.data.lens = 36.0 * J['f_px'] / w
    cam.data.clip_start, cam.data.clip_end = 0.05, 2000.0
    sc.collection.objects.link(cam)
    sc.camera = cam
    want = o['only'].split(',') if o['only'] else sorted(groups)
    for g in want:
        for x in lights:
            x.hide_render = x not in groups[g]
        t = time.time()
        sc.render.filepath = os.path.join(N, 'basis_%s.exr' % g)
        bpy.ops.render.render(write_still=True)
        exr_to_npy(sc.render.filepath)
        print('BASIS %s %.1fs' % (g, time.time() - t), flush=True)


if __name__ == '__main__':
    main()
