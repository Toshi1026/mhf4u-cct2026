"""完成版の C（音声入りの mp4）から、タイムライン用の durations.json / moras.json を作り直す。

2026-12-09 作業環境の入れ替えで exports/v3/vo_C（ナレーションの wav と実測値）がなくなったときの復元用。
  <venv>/bin/python -I tools/v3/cutC/vo_recover.py exports/v3/master/C_master_audio.wav [out_dir]

  1) 各ビートの頭は edl/v3/SCRIPT_C_ig.md の時刻（BEATS_DOC）を、映像の切り替わりで確かめた値（CUT_FIX）で補正。
  2) ミックスの音声を行ごとに切り出して、vo_align と同じ CTC 強制アラインメントでモーラ時刻を出す（効果音・音楽が乗っているので
     素の wav よりは粗い）。声の頭 v0 は timeline_c と同じ式（t + LEAD + PRE）で決め、モーラはそこからの秒にする。
  3) durations は timeline_c の長さの式を逆に解いて、ビートの境目のフレームがそのまま再現されるようにする。
     02 の長さは 03 の「コ」で決まるので、「コ」の時刻は境目から逆算（アラインメントの値とずれを表示して確かめる）。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import vo_align as VA          # noqa: E402

FPS = 30
# 頭のフレーム（SCRIPT_C_ig.md の秒×30 を、カットの位置で確かめたもの。12 以降は文書より 1〜2 フレーム遅いのでカットに合わせた）。
START = {'01': 0, '02': 143, '03': 184, '04': 249, '05': 323, '06': 382, '07': 428, '08': 495, '09': 554,
         '10': 605, '11': 707, '12': 805, '13': 868, '14': 928, '15': 1016, '16': 1082}
END = 1154
MORAS = {
    '01': 'アニメナラアクヤクワパンチイッパツデソラノカナタエ',
    '03': 'デモゲンジツダトコオナル',
    '04': 'パンチノイリョクワヤクセンヨンヒャクトン',
    '05': 'ゾウニヒャクゴジュットウブン',
    '06': 'マッハロクテンナナ',
    '07': 'タカサヒャクサンジュウニキロ',
    '08': 'ウチュウマデキチャイマシタ',
    '09': 'ソシテゴフンハンゴ',
    '11': 'オチタノワタイヘイヨウトニヨドガワガデアウウミ',
    '12': 'メノマエニシイサイドマゼ',
    '13': 'ウミオミナガラパスタトスイイツ',
    '14': 'オクジョウカラタイヘイヨウ',
    '15': 'アクヤクモココナラワルクナイカモ',
}
SMALL = set('ャュョァィゥェォ')


def split(s):
    out = []
    for c in s:
        if c in SMALL and out:
            out[-1] += c
        else:
            out.append(c)
    return out


def main(wav, out_dir):
    import soundfile as sf
    import timeline_c as TL
    x, sr = sf.read(wav, dtype='float32', always_2d=True)
    x = x.mean(1)
    keys = sorted(START)
    t = {k: START[k] / FPS for k in keys}
    t_end = {k: (START[keys[i + 1]] if i + 1 < len(keys) else END) / FPS for i, k in enumerate(keys)}
    v0 = {}
    for k in MORAS:
        v0[k] = t['02'] + TL.LEAD02 if k == '03' else t[k] + TL.LEAD + TL.PRE.get(k, 0)
    off = json.load(open(VA.OFFSETS))
    mor, rep = {}, {}
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, '_seg.wav')
    for k, s in MORAS.items():
        seq = split(s)
        a = max(0.0, v0[k] - 0.25)
        b = t_end[k] + (0.6 if k == '03' else 0.25)
        if k == '03':
            b = t_end['03']
        sf.write(tmp, x[int(a * sr):int(b * sr)], sr)
        al, sc = VA.ctc(tmp, seq)
        ts = VA.assemble(tmp, al, off)
        mor[k] = [[m, round(a + tt - v0[k], 3)] for m, tt in zip(seq, ts)]
        rep[k] = dict(score=round(sc, 1), first=round(a + ts[0] - v0[k], 3), last_end=round(a + al[-1][2] - v0[k], 3))
        print(k, rep[k], ' '.join('%s%.2f' % (m, tt) for m, tt in mor[k]), flush=True)
    os.remove(tmp)
    # 長さを境目から逆算
    dur = {}
    for k in MORAS:
        d = t_end[k] - t[k]
        if k == '01':
            dur[k] = d - TL.LEAD - TL.GLINT_AFTER - TL.BREATH
        elif k == '03':
            dur[k] = rep[k]['last_end']
        else:
            dur[k] = max(0.3, d - TL.LEAD - TL.PRE.get(k, 0) - TL.GAP - TL.TAIL.get(k, 0))
        dur[k] = round(dur[k], 4)
    # 02 の長さ＝ LEAD02 + コ − PRE_KO → コ を境目から
    ko = t_end['02'] - t['02'] - TL.LEAD02 + TL.PRE_KO
    print('03 コ: align %.3f  boundary %.3f' % (mor['03'][TL.KO_INDEX][1], ko))
    mor['03'][TL.KO_INDEX][1] = round(ko, 4)
    # 03 の終わり＝ round((v0 + コ) * FPS) + POST_KO → 合わないときは表示
    e03 = round((v0['03'] + ko) * FPS) + TL.POST_KO
    print('03 end: formula %d  cut %d' % (e03, START['04']))
    os.makedirs(out_dir, exist_ok=True)
    json.dump(dur, open(os.path.join(out_dir, 'durations.json'), 'w'), indent=1)
    json.dump(mor, open(os.path.join(out_dir, 'moras.json'), 'w'), ensure_ascii=False)
    json.dump(dict(source=os.path.basename(wav), start=START, report=rep), open(os.path.join(out_dir, 'recover.json'), 'w'),
              ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', '..', 'exports', 'v3', 'vo_C'))
