"""サイネージの写真カット（パスタ・ケーキ）を、写真の奥行きから作った 3D の面と Blender のカメラで描く。

  blender -b -noaudio --python tools/v3/blender/sg_scene.py -- --shot pasta30 [--only 0,80] [--scale 100] [--spp 24]

これまで（build_sg.PhotoTilt）は写真を平らなまま切り出して動かしていた。ここでは
  ・写真の奥行き（sg_prep.py：Depth Anything V2 Small の視差）を距離（m）にして、写真の画角どおりに面を立てる
  ・カメラは、これまでと同じ構図の動き（切り出しの中心・大きさ＝レンズのシフト・焦点距離）をなぞりながら、
    被写体（皿）へ少しだけ近づく。被写体の大きさは同じに保つので、手前（グラス）と奥（窓・海）だけが
    本物の視差で動く（台車の移動のような立体感）
  ・ピントは皿。奥の窓と海は Blender の被写界深度でやわらかくぼける
出力：exports/v3/blender/sg/<shot>/NNNNN.png（16bit、表示値。build_sg がカットの i コマ目として読む）。
"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
E = os.path.join(ROOT, 'exports', 'v3', 'blender', 'sg')


def args():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    o = dict(shot='pasta30', spp=24, scale=100, only=None, frames=None)
    for i in range(0, len(a), 2):
        o[a[i].lstrip('-')] = a[i + 1]
    o['spp'], o['scale'] = int(o['spp']), int(o['scale'])
    return o


def linear_move(u, edge=0.10):
    """build_sg.linear_move と同じ（一定の速さ、最初と最後の 10% だけなめらかに加減速）。"""
    u = min(max(u, 0.0), 1.0)
    e = edge
    v = 1.0 / (1 - e)
    if u < e:
        return v * u * u / (2 * e)
    if u > 1 - e:
        return 1 - v * (1 - u) ** 2 / (2 * e)
    return v * (u - e / 2)


def blur(a, s):
    """ガウスのぼかし（numpy だけ。Blender の Python には cv2 がない）。"""
    if s <= 0:
        return a
    r = int(3 * s)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    p = np.pad(a, r, mode='edge')
    p = np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 0, p)
    return np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 1, p)


def depth_m(S):
    """視差 → 距離（m）。1/z を視差の 1 次式に：被写体の所（最後の構図の中心）で subj、いちばん遠い所で far。"""
    d = np.load(os.path.join(E, S['depth'])).astype(np.float64)
    h, w = d.shape
    cx, cy = int(S['x'] * w), int(S['y1'] * h)
    r = max(4, w // 80)
    ds = float(np.median(d[cy - r:cy + r, cx - r:cx + r]))
    df = float(np.percentile(d, 2))
    a = (1 / S['subj'] - 1 / S['far']) / (ds - df)
    b = 1 / S['subj'] - a * ds
    z = 1.0 / np.maximum(a * d + b, 1 / (S['far'] * 1.2))
    return np.clip(z, S['subj'] * 0.35, S['far'] * 1.2)


def build_mesh(S):
    w, h, f = S['w'], S['h'], S['f_px']
    z = depth_m(S)
    S['_zc0'] = center_depth(S, z)
    st = max(2, w // 1000)
    z = blur(z[::st, ::st], 0.8)                   # 1 マス＝st px。段差の縁を少しだけ丸める（尖りを出さない）
    ny, nx = z.shape
    py, px = np.mgrid[0:ny, 0:nx].astype(np.float64)
    px, py = px * st + st / 2, py * st + st / 2
    X = (px - w / 2) / f * z
    Y = -(py - h / 2) / f * z
    V = np.stack([X, Y, -z], -1).reshape(-1, 3)
    idx = np.arange(nx * ny).reshape(ny, nx)
    q = np.stack([idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:], idx[:-1, :-1]], -1).reshape(-1, 4)   # 反時計回り（カメラ向き）
    me = bpy.data.meshes.new('photo')
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', V.astype(np.float32).ravel())
    me.loops.add(q.size)
    me.loops.foreach_set('vertex_index', q.astype(np.int32).ravel())
    me.polygons.add(len(q))
    me.polygons.foreach_set('loop_start', (np.arange(len(q)) * 4).astype(np.int32))
    me.update(calc_edges=True)
    uv = np.stack([px / w, 1 - py / h], -1).reshape(-1, 2)
    lay = me.uv_layers.new(name='uv')
    lay.data.foreach_set('uv', uv[q.ravel()].astype(np.float32).ravel())
    ob = bpy.data.objects.new('photo', me)
    bpy.context.scene.collection.objects.link(ob)
    mat = bpy.data.materials.new('photo')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    img = bpy.data.images.load(os.path.join(E, S['tex']))
    img.colorspace_settings.name = 'sRGB'
    tx = nt.nodes.new('ShaderNodeTexImage')
    tx.image = img
    tx.interpolation = 'Cubic'
    em = nt.nodes.new('ShaderNodeEmission')
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(tx.outputs['Color'], em.inputs['Color'])
    nt.links.new(em.outputs[0], out.inputs['Surface'])
    me.materials.append(mat)
    return ob


OVERSCAN = 1.04          # 近づいたときに面の縁（写真の外）が出ないよう、ほんの少し大きく


def center_depth(S, z):
    """最初の構図の画面の中心の距離（m）。"""
    h, w = z.shape
    cx, cy = int(S['x'] * w), int(S['y0'] * h)
    r = max(4, w // 60)
    return float(np.median(z[max(0, cy - r):cy + r, cx - r:cx + r]))


def cam_at(S, i):
    """コマ i のカメラ：位置（m）・焦点距離（画面の px）・シフト（画面の px）。"""
    n = S['n']
    u = linear_move(i / max(1, n - 1))
    w, h, f = S['w'], S['h'], S['f_px']
    cxp, cyp = S['x'] * w, (S['y0'] + (S['y1'] - S['y0']) * u) * h
    s = (S['z0'] + (S['z1'] - S['z0']) * u) * S['W'] / w
    fo = f * s
    sub = S['subj']
    Q = np.array([(cxp - w / 2) / f * sub, -(cyp - h / 2) / f * sub, -sub])      # 今の画面の中心（被写体の距離）
    # 近づく向き：最後の構図の中心（皿）へ
    D = np.array([(cxp - w / 2) / f, -(S['y1'] * h - h / 2) / f, -1.0])
    D /= np.linalg.norm(D)
    T = D * S['push'] * u
    dq = -(Q[2] - T[2])
    f2 = fo * dq / sub                                # 被写体の距離での大きさを保つ
    sx = f2 * (Q[0] - T[0]) / dq
    sy = f2 * (Q[1] - T[1]) / dq
    # ピント送り：はじめは画面の中心にある物（窓の外の海）、構図が下りきる前に被写体（皿）へ
    z0 = S['_zc0'] if S.get('rack') else dq
    x = min(max((u - 0.30) / 0.40, 0.0), 1.0)
    x = x * x * (3 - 2 * x)
    fd = math.exp(math.log(z0) * (1 - x) + math.log(dq) * x)
    return T, f2 * OVERSCAN, sx * OVERSCAN, sy * OVERSCAN, fd


def main():
    o = args()
    S = json.load(open(os.path.join(E, 'shots.json')))[o['shot']]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    cy = sc.cycles
    cy.device = 'CPU'
    cy.samples = o['spp']
    cy.use_adaptive_sampling = False
    cy.use_denoising = False
    cy.max_bounces = 0
    cy.filter_width = 1.0
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = S['W'], S['H']
    sc.render.resolution_percentage = o['scale']
    sc.view_settings.view_transform = 'Standard'
    sc.view_settings.look = 'None'
    sc.view_settings.exposure = 0.0
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '16'
    sc.render.image_settings.color_mode = 'RGB'
    sc.world = bpy.data.worlds.new('w')
    sc.world.color = (0, 0, 0)
    build_mesh(S)
    cd = bpy.data.cameras.new('cam')
    cd.sensor_fit = 'HORIZONTAL'
    cd.sensor_width = 36.0
    cd.clip_start, cd.clip_end = 0.01, 100.0
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = S['fstop']
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    out = os.path.join(E, o['shot'])
    os.makedirs(out, exist_ok=True)
    idx = range(S['n'])
    if o['frames']:
        a, b = map(int, o['frames'].split('-'))
        idx = range(a, b + 1)
    if o['only']:
        idx = [int(x) for x in o['only'].split(',')]
    for i in idx:
        path = os.path.join(out, '%05d.png' % i)
        if os.path.exists(path) and not o['only']:
            continue
        T, f2, sx, sy, dq = cam_at(S, i)
        cam.location = tuple(T)
        cd.lens = 36.0 * f2 / S['W']
        cd.shift_x = sx / S['W']
        cd.shift_y = sy / S['W']
        cd.dof.focus_distance = dq
        t = time.time()
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print('SG %s %d %.1fs' % (o['shot'], i, time.time() - t), flush=True)


if __name__ == '__main__':
    main()
