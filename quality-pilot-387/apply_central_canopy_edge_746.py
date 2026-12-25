"""After 742, replace feathered atlas with source-only alpha correction."""
from pathlib import Path
import bpy
p=Path.cwd()/'quality-pilot-387/central-canopy-739';mat=bpy.data.materials['742 central photograph-supported foliage surface'];tex=next(n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE');tex.image=bpy.data.images.load(str(p/'canopy-native-radiance-no-grid-746.png'));tex.image.pack()
