"""Candidate global dusk sky radiance from 24 training panoramas across route.
One fixed environment image, physically reflected; day/night modes unchanged."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';s=bpy.context.scene;n=s.world.node_tree.nodes;env=next(x for x in n if x.type=='TEX_ENVIRONMENT');env.image=bpy.data.images.load(str(p/'dusk-sky-global-485.png'),check_existing=True);env.image.pack()
rep={'singleWorldEnvironment':True,'mode':'dusk','source':'24 frozen training panorama directional consensus','limits':'Source-level heldout improvement verified; actual renderer comparison required. Day/night other environment textures unchanged.'};(p/'dusk-sky-global-485-applied.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-485-global-sky-candidate.blend'))
