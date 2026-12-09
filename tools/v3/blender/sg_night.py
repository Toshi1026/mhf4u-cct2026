"""サイネージ カット 6（建物の昼 → 夜）：灯りごとの光を Blender で描く（光の「素」の画像）。

  blender -b -noaudio --python tools/v3/blender/sg_night.py -- [--only bulbs0,sign] [--scale 100] [--spp 128]

昼の写真の奥行き（sg_night_prep.py）から建物の面（壁・軒・ひさし・トラック）を立て、写真の色を拡散面の色にする。
灯り（軒の電球 21 個を 7 組・屋根の下の灯り・看板のうしろの光・2 つの窓・入口の光）を 1 組ずつ点けて描き、
線形の光のまま EXR で書き出す（exports/v3/blender/sg/night/basis_<組>.exr）。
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


def args():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = dict(only=None, scale=100, spp=128)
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


def main():
    o = args()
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
    cy.diffuse_bounces = 2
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
    # 材質：写真の色の拡散面＋組ごとの光る所（マスク × 色 × 強さ）
    mat = ob.data.materials[0]
    nt = mat.node_tree
    tx = next(n for n in nt.nodes if n.type == 'TEX_IMAGE')
    em = next(n for n in nt.nodes if n.type == 'EMISSION')
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    df = nt.nodes.new('ShaderNodeBsdfDiffuse')
    nt.links.new(tx.outputs['Color'], df.inputs['Color'])
    mk = nt.nodes.new('ShaderNodeTexImage')
    mk.interpolation = 'Linear'
    mul = nt.nodes.new('ShaderNodeMix')
    mul.data_type = 'RGBA'
    mul.blend_type = 'MULTIPLY'
    mul.inputs['Factor'].default_value = 1.0
    nt.links.new(mk.outputs['Color'], mul.inputs['A'])
    nt.links.new(mul.outputs['Result'], em.inputs['Color'])
    add = nt.nodes.new('ShaderNodeAddShader')
    nt.links.new(df.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs['Surface'])
    mat.cycles.emission_sampling = 'NONE'        # 写真の面（数百万の三角形）を光源として数えない（光る所は見えるだけ）
    masks = dict(sign=mask_image('halo.png'), windows=mask_image('windows.png'))
    blank = bpy.data.images.new('blank', 4, 4, alpha=False)
    # 灯り
    groups = {}

    def point(name, pos, power, color, radius, grp, core=0.0):
        ld = bpy.data.lights.new(name, 'POINT')
        ld.energy, ld.color, ld.shadow_soft_size = power, color, radius
        lo = bpy.data.objects.new(name, ld)
        lo.location = pos
        sc.collection.objects.link(lo)
        groups.setdefault(grp, []).append(lo)
        if core > 0:                                   # 電球そのもの（光る小さな球）
            bpy.ops.mesh.primitive_uv_sphere_add(radius=core, location=pos, segments=12, ring_count=8)
            b = bpy.context.active_object
            m = bpy.data.materials.new(name + 'm')
            m.use_nodes = True
            m.node_tree.nodes.clear()
            e = m.node_tree.nodes.new('ShaderNodeEmission')
            e.inputs['Color'].default_value = (*color, 1)
            e.inputs['Strength'].default_value = 60.0
            oo = m.node_tree.nodes.new('ShaderNodeOutputMaterial')
            m.node_tree.links.new(e.outputs[0], oo.inputs['Surface'])
            b.data.materials.append(m)
            b.visible_shadow = False
            groups[grp].append(b)

    nb = len(J['bulbs'])
    for i, (x, y) in enumerate(J['bulbs']):
        point('bulb%d' % i, unproject(J, z, x, y, 0.15), 6.0, WARM, 0.02, 'bulbs%d' % (i * N_GROUP // nb), core=0.05)
    for i, (x, y) in enumerate(J['eaves']):
        point('eave%d' % i, unproject(J, z, x, y, 0.5), 40.0, WARM, 0.15, 'eaves')
    ex, ey = J['entrance']
    pe = unproject(J, z, ex, ey, -1.5)
    ad = bpy.data.lights.new('entrance', 'AREA')
    ad.shape, ad.size, ad.size_y, ad.energy, ad.color = 'RECTANGLE', 3.5, 1.5, 2500.0, STORE
    ae = bpy.data.objects.new('entrance', ad)
    ae.location = (pe[0], pe[1] + 1.2, pe[2])
    ae.rotation_euler = (math.radians(-60), 0, 0)          # 下向き＋少し手前（ひさしの下と地面・トラック）
    sc.collection.objects.link(ae)
    groups['entrance'] = [ae]
    groups['sign'] = []
    groups['windows'] = []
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
        if g in masks:
            mk.image = masks[g]
            mul.inputs['B'].default_value = (*(WARM_W), 1)
            em.inputs['Strength'].default_value = 1.0
        else:
            mk.image = blank
            em.inputs['Strength'].default_value = 0.0
        t = time.time()
        sc.render.filepath = os.path.join(N, 'basis_%s.exr' % g)
        bpy.ops.render.render(write_still=True)
        print('BASIS %s %.1fs' % (g, time.time() - t), flush=True)


if __name__ == '__main__':
    main()
