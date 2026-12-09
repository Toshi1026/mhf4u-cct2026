"""案C 03 ショット A（草原のパンチ：打ち上がってからの爆発）のかたまりと地面の穴を Blender（Cycles）で
→ exports/v3/blender/punch/{ground,far,near}/NNNNN.png（地面の穴と草への影／悪役より奥のかたまり／手前のかたまり）

  blender -b -noaudio --python tools/v3/blender/punch_scene.py -- [--frames 199-214] [--spp 16] [--only 203]

材料は export_punch.py（c03.chunks_A と ks・カメラ CAM_A）。かたまりの飛び方・時間は c03 と同じ（効果音・揺れが合っている）。
Blender で変わるのは見え方：立体の土くれ・岩・裏が土の芝の板・粘土、日の光と影（草に落ちる影はシャドウキャッチャー）、
動きのぶれ（中の時間の速さのまま、0.55 フレームのうしろへのぶれ）、ピント（12 m、これまでのぼけの量に合わせた絞り）、
地面の裂けた穴（えぐれ・めくれた芝の縁）。空・草・悪役・拳・砂煙・衝撃波の殻・揺れ・テロップは c03 のまま（板を重ねる）。
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crater_scene as CS                                            # noqa: E402

DATA = os.path.join(CS.ROOT, 'exports', 'v3', 'blender', 'punch')


def args():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = dict(frames='199-214', spp=16, scale=100, only=None, out=DATA)
    for i in range(0, len(a), 2):
        o[a[i].lstrip('-')] = a[i + 1]
    o['spp'], o['scale'] = int(o['spp']), int(o['scale'])
    return o


# ---------------------------------------------------------------- 材料
def turf_material():
    """芝の板：上の面（物体の上向き）は草、ほかは土と根。"""
    mat = bpy.data.materials.new('turf')
    nb = CS.NB(mat)
    tc = nb.node('ShaderNodeTexCoord')
    nz = nb.sep(tc.outputs['Normal'])[2]
    pos = tc.outputs['Object']
    top = nb.smooth(0.15, 0.55, nz)
    grass = nb.mix(nb.noise(pos, 9.0, 4, 0.6), CS.srgb('2C5A2A'), CS.srgb('5E8F45'))
    soil = nb.mix(nb.noise(pos, 6.0, 4, 0.6), CS.srgb('3A2E24'), CS.srgb('6A5644'))
    col = nb.mix(top, soil, grass)
    oi = nb.node('ShaderNodeObjectInfo')
    col = nb.scale_rgb(col, nb.math('ADD', 0.8, nb.math('MULTIPLY', oi.outputs['Random'], 0.4)))
    bsdf = nb.node('ShaderNodeBsdfPrincipled', in_Roughness=0.9)
    nb.link(col, bsdf.inputs['Base Color'])
    bump = nb.node('ShaderNodeBump', in_Strength=0.6, in_Distance=0.02)
    nb.link(nb.noise(pos, 30.0, 3, 0.6), bump.inputs['Height'])
    nb.link(bump.outputs[0], bsdf.inputs['Normal'])
    out = nb.node('ShaderNodeOutputMaterial')
    nb.link(bsdf.outputs[0], out.inputs['Surface'])
    return mat


def hole_material():
    """穴：えぐれた新しい土（内側は暗く湿った土、縁はめくれた芝）。外の輪は透明にして下の草（板）へつなぐ。"""
    mat = bpy.data.materials.new('hole')
    nb = CS.NB(mat)
    R = nb.value(5.0, 'R')
    geo = nb.node('ShaderNodeNewGeometry')
    pos = geo.outputs['Position']
    px, py, pz = nb.sep(pos)
    cxy = nb.node('ShaderNodeCombineXYZ')
    nb.link(px, cxy.inputs[0])
    nb.link(py, cxy.inputs[1])
    vl = nb.node('ShaderNodeVectorMath', operation='LENGTH')
    nb.link(cxy.outputs[0], vl.inputs[0])
    q = nb.math('DIVIDE', vl.outputs['Value'], R.outputs[0])          # 0..1.35
    n1 = nb.noise(pos, 1.2, 4, 0.6)
    n2 = nb.noise(pos, 7.0, 3, 0.6)
    soil = nb.mix(n1, CS.srgb('2E241C'), CS.srgb('5C4A3A'))
    soil = nb.scale_rgb(soil, nb.math('ADD', 0.75, nb.math('MULTIPLY', n2, 0.5)))
    deep = nb.smooth(0.85, 0.2, q)
    soil = nb.mix(nb.math('MULTIPLY', deep, 0.6), soil, CS.srgb('1C1612'))
    turf = nb.mix(n2, CS.srgb('2E5E2E'), CS.srgb('5C8A48'))
    lipm = nb.smooth(0.98, 1.12, nb.math('ADD', q, nb.math('MULTIPLY', nb.math('SUBTRACT', n1, 0.5), 0.12)))
    col = nb.mix(lipm, soil, turf)
    bsdf = nb.node('ShaderNodeBsdfPrincipled', in_Roughness=0.95)
    nb.link(col, bsdf.inputs['Base Color'])
    bump = nb.node('ShaderNodeBump', in_Strength=0.8, in_Distance=0.05)
    nb.link(nb.noise(pos, 4.0, 5, 0.65), bump.inputs['Height'])
    nb.link(bump.outputs[0], bsdf.inputs['Normal'])
    tr = nb.node('ShaderNodeBsdfTransparent')
    mx = nb.node('ShaderNodeMixShader')
    nb.link(nb.smooth(1.18, 1.32, nb.math('ADD', q, nb.math('MULTIPLY', nb.math('SUBTRACT', n1, 0.5), 0.15))), mx.inputs[0])
    nb.link(bsdf.outputs[0], mx.inputs[1])
    nb.link(tr.outputs[0], mx.inputs[2])
    out = nb.node('ShaderNodeOutputMaterial')
    nb.link(mx.outputs[0], out.inputs['Surface'])
    return mat, R


def hole_mesh(nr=40, ns=120):
    rs = np.linspace(0, 1.35, nr + 1)
    th = np.arange(ns) * 2 * np.pi / ns
    co = [(0.0, 0.0, 0.0)]
    for r in rs[1:]:
        for t in th:
            co.append((r * math.cos(t), r * math.sin(t), 0.0))
    faces = []
    for j in range(ns):
        faces.append((0, 1 + j, 1 + (j + 1) % ns))
    for i in range(nr - 1):
        a, b = 1 + i * ns, 1 + (i + 1) * ns
        for j in range(ns):
            k = (j + 1) % ns
            faces.append((a + j, a + k, b + k, b + j))
    me = bpy.data.meshes.new('hole')
    me.from_pydata(co, [], faces)
    me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    ob = bpy.data.objects.new('hole', me)
    bpy.context.scene.collection.objects.link(ob)
    base = np.array(co, np.float64)
    return ob, base


def shape_hole(ob, base, R, rng_ph):
    """半径 R の穴：お椀（深さ 0.32R）＋めくれて盛り上がった縁（角度でちぎれる）。"""
    x, y = base[:, 0], base[:, 1]
    q = np.hypot(x, y)
    th = np.arctan2(y, x)
    wob = sum(a * np.sin(k * th + p) for (k, a), p in zip(((5, 0.06), (11, 0.04), (23, 0.025)), rng_ph))
    qq = q / (1 + wob)
    bowl = -0.32 * R * np.clip(1 - qq ** 2, 0, 1) ** 0.8
    lip = 0.10 * R * np.exp(-((qq - 1.03) / 0.10) ** 2) * (1 + 1.5 * wob)
    z = bowl + lip
    co = np.stack([x * R, y * R, z], 1).astype(np.float32)
    ob.data.vertices.foreach_set('co', co.ravel())
    ob.data.update()


# ---------------------------------------------------------------- 場面
def build(sc, geo, meta):
    eye, tgt = CS.B(meta['eye']), CS.B(meta['tgt'])
    cd = bpy.data.cameras.new('cam')
    cd.sensor_fit = 'VERTICAL'
    cd.sensor_height = 24.0
    cd.angle_y = math.radians(meta['fov'])
    cd.clip_start, cd.clip_end = 0.3, 5000.0
    cd.dof.use_dof = True
    cd.dof.focus_distance = float(meta['focus'])
    # これまでのぼけ：ガウスの σ ≒ 26·|1/z − 1/12| px → 錯乱円の径 ≒ 2.5σ ＝ fpx·口径·|…| → 口径 ≒ 2.9 cm
    fpx = 0.5 * 1920 / math.tan(math.radians(meta['fov']) / 2)
    ap = 26.0 * 2.5 / fpx
    cd.dof.aperture_fstop = (cd.lens / 1000.0) / ap * 1.6
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.location = eye
    cam.rotation_euler = (tgt - eye).to_track_quat('-Z', 'Y').to_euler()
    # 地面（影を受けるだけ）
    bpy.ops.mesh.primitive_plane_add(size=400.0)
    gnd = bpy.context.active_object
    gnd.name = 'ground'
    gnd.is_shadow_catcher = True
    # 穴
    hole, base = hole_mesh()
    hm, HR = hole_material()
    hole.data.materials.append(hm)
    # かたまり
    mats = [CS.solid_material('soil', ('3F3328', '6B5A48')), CS.solid_material('rock', ('5E5A55', '8E8981'), rough=0.8),
            turf_material(), CS.solid_material('clay', ('6E604F', '94846E'))]
    meshes = [[CS.rock_mesh('pc%d_%d' % (k, j), 40 + 10 * k + j, squash=0.45 if k == 2 else 0.8) for j in range(4)]
              for k in range(4)]
    for k in range(4):
        for m in meshes[k]:
            m.materials.append(mats[k])
    col = bpy.data.collections.new('chunks')
    sc.collection.children.link(col)
    rng = np.random.default_rng(31)
    chunks = []
    for j in range(len(geo['T0'])):
        k = int(geo['kind'][j])
        ob = bpy.data.objects.new('pch%04d' % j, meshes[k][j % 4])
        s = float(geo['size'][j]) * 1.25
        ob.scale = (s, s * rng.uniform(0.75, 1.1), s * float(geo['aspect'][j]))
        col.objects.link(ob)
        chunks.append(ob)
    return cam, gnd, (hole, base, HR), chunks


def keyframe(sc, geo, meta, chunks, f0, f1):
    """かたまり：中の時間 s（実時間 k の関数、0.25 フレームごとの表）で放物線と回転。"""
    tab = {}
    for fr in meta['frames']:
        for kk, ss in fr['sub']:
            tab[round(kk, 3)] = ss
    ks_k = np.array(sorted(tab))
    ks_s = np.array([tab[k] for k in ks_k])
    launch = meta['launch']
    P0, V, T0, g, tl = geo['P0'], geo['V'], geo['T0'], float(geo['g']), geo['t_land']
    rng = np.random.default_rng(7)
    axis = rng.normal(0, 1, (len(T0), 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    spin = np.abs(geo['spin']) * 2.2
    ts = np.arange(f0 - 1.0, f1 + 0.5, 0.25)
    for j, ob in enumerate(chunks):
        ob.rotation_mode = 'AXIS_ANGLE'
        for t in ts:
            s = float(np.interp(t - launch, ks_k, ks_s))
            tau = max(s - T0[j], 0.0)
            p = P0[j] + V[j] * tau
            p = (p[0], max(p[1] - 0.5 * g * tau * tau, 0.0), p[2])
            ob.location = CS.B(p)
            ob.rotation_axis_angle = (float(spin[j] * tau), *axis[j])
            ob.keyframe_insert('location', frame=t)
            ob.keyframe_insert('rotation_axis_angle', frame=t)
    for ob in chunks:
        if ob.animation_data and ob.animation_data.action:
            for fc in ob.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = 'LINEAR'
    return ks_k, ks_s


def live_depth(geo, meta, s, cam_eye, cam_f):
    tau = np.clip(s - geo['T0'], 0, None)
    P = geo['P0'] + geo['V'] * tau[:, None]
    P[:, 1] = np.maximum(P[:, 1] - 0.5 * float(geo['g']) * tau * tau, 0.0)
    z = (P - cam_eye) @ cam_f
    live = (s > geo['T0']) & (s < geo['t_land'])
    return live, z


def main():
    o = args()
    meta = json.load(open(os.path.join(DATA, 'frames.json')))
    geo = dict(np.load(os.path.join(DATA, 'geo.npz')))
    sc = CS.reset()
    CS.setup_render(sc, dict(spp=o['spp'], scale=o['scale'], view='Standard', exposure='-0.7'))
    sc.render.motion_blur_shutter = 0.22               # 短いシャッター（爆発の撮り方）：かたまりがくっきり、迫力が出る
    sc.render.motion_blur_position = 'END'          # これまでのぶれはうしろへ（t − 0.55 … t）
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = 'RGBA'
    CS.world_and_light(sc, meta)
    cam, gnd, (hole, base, HR), chunks = build(sc, geo, meta)
    a, b = map(int, o['frames'].split('-'))
    frames = [fr for fr in meta['frames'] if a <= fr['f'] <= b]
    if o['only']:
        want = set(int(x) for x in o['only'].split(','))
        frames = [fr for fr in frames if fr['f'] in want]
    keyframe(sc, geo, meta, chunks, a, b)
    eye = np.array(meta['eye'])
    f = np.array(meta['tgt']) - eye
    f /= np.linalg.norm(f)
    d0 = float(meta['d0'])
    ph = np.random.default_rng(9).uniform(0, 6.3, 3)
    import time
    for fr in frames:
        t0 = time.time()
        fa = fr['f']
        if not o['only'] and os.path.exists(os.path.join(o['out'], 'near', '%05d.png' % fa)):
            continue                                   # 描き終えたフレーム（途中で止まっても続きから）
        sc.frame_set(fa)
        live, z = live_depth(geo, meta, fr['s'], eye, f)
        R = float(fr['hole'])
        hole.hide_render = R <= 0.0
        if R > 0:
            shape_hole(hole, base, R, ph)
            HR.outputs[0].default_value = R
        for pas in ('ground', 'far', 'near'):
            path = os.path.join(o['out'], pas, '%05d.png' % fa)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            for j, ob in enumerate(chunks):
                on = bool(live[j]) and z[j] > 0.3 and pas != 'ground' and ((z[j] >= d0) == (pas == 'far'))
                ob.hide_render = not (live[j] and (pas == 'ground' or on))
                ob.visible_camera = on                 # 地面の板：かたまりは見えないが草へ影を落とす
            gnd.hide_render = pas != 'ground'
            hole.hide_render = pas != 'ground' or R <= 0.0
            sc.render.filepath = path
            bpy.ops.render.render(write_still=True)
        print('PLATE %d k=%d s=%.2f hole %.1f %.1fs' % (fa, fr['k'], fr['s'], R, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
