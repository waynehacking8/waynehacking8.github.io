"""Kenney's kits take every colour from one strip of 16 by 4 cells; this writes the site's colours in its place.

    python strip.py factory|people OUT.png
"""
import sys
from PIL import Image

CELL, HIGH = 32, 128
# row: colour of the flat cell, then the top and the bottom of the shaded one; the cells come in such pairs
STRIPS = {
    "factory": {
        0: ["#fff2cc #fff6dc #f6dfa8"],
        1: ["#f3e3c3 #f3e3c3 #e3cda3", "#8d9a68 #9aa776 #66724a", "#d9a94e #e4ba66 #c48c34", "#b5512f #c0603a #a04526", "#a04526 #b5512f #8a3a20", "#7f8f94 #8c9ca1 #5f6f75", "#e6e4d6 #f1efe2 #c3c4b8", "#8a6d57 #97795f #664d3b"],
        2: ["#30251b #3d3024 #30251b", "#a3927a #ab9a82 #857560", "#5f5142 #6a5b4a #4d4033", "#cbb995 #e2d3b2 #b09d7b", "#fbf4e2 #fbf4e2 #e2d6bb", "#cda06c #d8ae7c #b5854f", "#a37444 #a37444 #855c34", "#dfba8b #e6c79c #c89e6b"],
        3: ["#c8b48d #d8c6a1 #ae9870", "#6d5a45 #7b6750 #574736", "#b8a37c #e4d4b1 #c2ad86", "#3d3024 #52432f #3d3024", "#a84a2b #b9583a #9c4125", "#c0a981 #d5c19b #b39c74", "#e0b768 #efcd86 #cf9c49", "#7f8d5f #93a172 #66734a"],
    },
    "people": {
        1: ["#b5512f #c0603a #a04526", "#f3e6c8 #f8eed8 #dfcba0", "#7a4a2f #87553a #5f3822", "#d9a94e #e4ba66 #c48c34", "#ecd9b4 #f1e2c4 #d8c092"],
        2: ["#dfa277 #e6ad84 #c98a5e", "#9a6040 #a56b4a #7c4a30", "#e6bd95 #ebc7a2 #d3a479", "#f1d9b8 #f4e0c5 #e2c39b", "#8d9a68 #9aa776 #66724a", "#e0b04f #e9c06c #cf9437", "#c96f3f #d17b4c #b35d30", "#a8452a #b5512f #8f3820"],
        3: ["#d8b47a #e0c08c #c39c5e", "#8a7358 #96805f #6d5a45", "#ecdcb8 #f4e8cc #d6c194", "#3d3024 #463829 #30251b", "#a3927a #ab9a82 #857560", "#52432f #5d4d38 #3d3024", "#c9b78f #d8c8a4 #ab976e", "#fbf4e2 #fbf4e2 #e2d6bb"],
    },
    "suburb": {
        1: ["#8d9a68 #9aa776 #66724a", "#e0b768 #efcd86 #cf9c49", "#d9a94e #e4ba66 #c48c34", "#b5512f #c0603a #a04526", "#7f8f94 #8c9ca1 #5f6f75", "#8a6d57 #97795f #664d3b", "#a37444 #b08250 #855c34", "#d8b47a #e0c08c #c39c5e"],
        2: ["#a3927a #ab9a82 #857560", "#5f5142 #6a5b4a #4d4033", "#cbb995 #e2d3b2 #b09d7b", "#fbf4e2 #fbf4e2 #e2d6bb", "#cda06c #d8ae7c #b5854f", "#8a6d57 #97795f #664d3b", "#dfba8b #e6c79c #c89e6b", "#f3e3c3 #f3e3c3 #e3cda3"],
        3: ["#3d3024 #463829 #30251b", "#8d9a68 #9aa776 #66724a", "#c96f3f #d17b4c #b35d30", "#d8b47a #e0c08c #c39c5e", "#6d5a45 #7b6750 #574736", "#8a7358 #96805f #6d5a45", "#b8a37c #c9b48d #a38e68", "#30251b #3d3024 #30251b"],
    },
    "castle": {
        2: ["#8d9a68 #9aa776 #66724a", "#d9a94e #e4ba66 #c48c34", "#c96f3f #d17b4c #b35d30", "#b5512f #c0603a #a04526", "#7f8f94 #8c9ca1 #5f6f75", "#e6e4d6 #f1efe2 #c3c4b8", "#8a6d57 #97795f #664d3b"],
        3: ["#3d3024 #463829 #30251b", "#6d5a45 #7b6750 #574736", "#a3927a #ab9a82 #857560", "#fbf4e2 #fbf4e2 #e2d6bb", "#cda06c #d8ae7c #b5854f", "#d8c6a1 #e2d3b2 #b39c74", "#b8a37c #c9b48d #a38e68", "#d8b47a #e0c08c #c39c5e"],
    },
    "streets": {
        0: ["#f3e3c3 #f3e3c3 #e3cda3"],
        1: ["#f3e3c3 #f3e3c3 #e3cda3", "#8d9a68 #9aa776 #66724a", "#d9a94e #e4ba66 #c48c34", "#c96f3f #d17b4c #b35d30", "#b5512f #c0603a #a04526", "#7f8f94 #8c9ca1 #5f6f75", "#e6e4d6 #f1efe2 #c3c4b8", "#a37444 #b08250 #855c34"],
        2: ["#3d3024 #463829 #30251b", "#8a7358 #96805f #6d5a45", "#6d5a45 #7b6750 #574736", "#cbb995 #e2d3b2 #b09d7b", "#fbf4e2 #fbf4e2 #e2d6bb", "#cda06c #d8ae7c #b5854f", "#a37444 #b08250 #855c34", "#dfba8b #e6c79c #c89e6b"],
        3: ["#6d5a45 #6d5a45 #6d5a45", "#6d5a45 #6d5a45 #6d5a45", "#7b6750 #7b6750 #7b6750", "#cbb995 #cbb995 #cbb995", "#c96f3f #c96f3f #c96f3f", "#d9a94e #e4ba66 #c48c34", "#d9a94e #e4ba66 #c48c34", "#8d9a68 #9aa776 #66724a"],
    },
    "train": {
        1: ["#b5512f #c0603a #a04526", "#2f6672 #397683 #265661", "#f7e3ae #fbecc4 #efd392", "#8a6d57 #97795f #664d3b", "#8a6d57 #97795f #664d3b"],
        2: ["#fbf4e2 #fbf4e2 #e2d6bb", "#2f6672 #397683 #265661", "#8a6243 #97704f #6d4c33", "#dfba8b #e6c79c #c89e6b", "#f3e3c3 #f3e3c3 #e3cda3", "#8d9a68 #9aa776 #66724a", "#e0ac4a #ecbd62 #cf9437", "#c96f3f #d17b4c #b35d30"],
        3: ["#f7e3ae #fbecc4 #efd392", "#f3e3c3 #f8ecd2 #e0cba4", "#c48c34 #d09a44 #a87528", "#c96f3f #d17b4c #b35d30", "#3d3024 #463829 #30251b", "#54483c #65584a #40362c", "#4d4033 #5a4b3c #3d3024", "#d9cfb8 #e6dcc6 #b5aa92"],
    },
    "cars": {
        0: ["#e6e4d6 #f1efe2 #c3c4b8", "#8a6d57 #97795f #664d3b", "#c96f3f #d17b4c #b35d30"],
        1: ["#8a6d57 #97795f #664d3b", "#dfba8b #e6c79c #c89e6b", "#f3e3c3 #f3e3c3 #e3cda3", "#8d9a68 #9aa776 #66724a", "#d9a94e #e4ba66 #c48c34", "#c96f3f #d17b4c #b35d30", "#b5512f #c0603a #a04526", "#7f8f94 #8c9ca1 #5f6f75"],
        2: ["#cbb995 #e2d3b2 #b09d7b", "#3d3024 #463829 #30251b", "#3d3024 #463829 #30251b", "#8a7358 #96805f #6d5a45", "#5f5142 #6a5b4a #4d4033", "#a3927a #ab9a82 #857560", "#fbf4e2 #fbf4e2 #e2d6bb", "#cda06c #d8ae7c #b5854f"],
        3: ["#fbf4e2 #fbf4e2 #e2d6bb", "#d9a94e #e4ba66 #c48c34", "#b5512f #c0603a #a04526", "#7f8f94 #8c9ca1 #5f6f75", "#8d9a68 #9aa776 #66724a", "#a3927a #ab9a82 #857560", "#e0b768 #efcd86 #cf9c49", "#c96f3f #d17b4c #b35d30"],
    },
}


def rgb(c): return [int(c[i:i + 2], 16) for i in (1, 3, 5)]


strip = Image.new("RGB", (16 * CELL, 4 * HIGH), "#fff2cc"); px = strip.load()
for row, pairs in STRIPS[sys.argv[1]].items():
    for i, pair in enumerate(pairs):
        flat, top, low = pair.split()
        for j, (a, b) in enumerate([(rgb(flat), rgb(flat)), (rgb(top), rgb(low))]):
            for y in range(HIGH):
                v = tuple(round(a[k] + (b[k] - a[k]) * y / (HIGH - 1)) for k in range(3))
                for x in range(CELL): px[(2 * i + j) * CELL + x, row * HIGH + y] = v
strip.save(sys.argv[2])
