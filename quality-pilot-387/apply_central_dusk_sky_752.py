"""Temporary actual local dusk sky A/B. Existing renderer uses baseSky
for the dusk mode and separate day/night skies, so other modes unchanged.
The candidate is limited to central-area validation before deployment."""
import bpy
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/central-sky-752';env=next(n for n in bpy.context.scene.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT');env.image=bpy.data.images.load(str(p/'central-sky-local-752.png'),check_existing=True);env.image.pack()
print('752 central dusk source sky applied',flush=True)
