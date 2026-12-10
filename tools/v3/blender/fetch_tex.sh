#!/usr/bin/env bash
# Blender の場面で使う写真テクスチャ（Poly Haven・CC0：商用可・表記不要）を exports/v3/blender/tex に落とす。
# https://polyhaven.com/license
set -euo pipefail
T="$(cd "$(dirname "$0")/../../.." && pwd)/exports/v3/blender/tex"
mkdir -p "$T"
get() {  # 名前 種類 解像度
  local f="$T/$1_$2_$3.jpg"
  [ -s "$f" ] || curl -sSf -m 300 -o "$f" "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/$3/$1/$1_$2_$3.jpg"
}
get aerial_grass_rock diff 4k
for a in rock_face brown_mud_rocks_01 leafy_grass cliff_side; do get "$a" diff 2k; done
echo "ok: $T"
