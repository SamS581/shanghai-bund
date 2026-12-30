"""Small private east-facing daylight scene. Input must be the CP1401
sector extracted from CP1414. Do not run this on a full native cache."""
import bpy
import sys
import runpy
from pathlib import Path

s=bpy.context.scene
out=Path(sys.argv[sys.argv.index('--')+1]).resolve()
if out.exists() or out.suffix!='.blend' or len(s.objects)>2000:
    raise ValueError('Use a new private .blend and an eastern sector')
driver=runpy.run_path(str(Path(__file__).with_name('skyline_1422.py')))
driver['compose'](s,True)
fallback=driver['stage']('pearl_1415')['finish']('Distant unobserved bays',(.105,.141,.161))
def projections(tree):
    for n in tree.nodes:
        if n.type=='GROUP' and n.node_tree and projections(n.node_tree):
            return True
        if n.type=='TEX_IMAGE' and n.image and any(k in n.image.name for k in
                ('-city-','-far-','-day-','-dusk-','-night-','-gated')):
            return True
    return False

replaced=set()
for obj in list(s.objects):
    if obj.hide_render or 'hedge' in obj.name or (
            obj.name.startswith('photographic paving band') and not obj.name.endswith('tile-10')):
        s.collection.objects.unlink(obj)
        continue
    if obj.type!='MESH':
        continue
    for slot in obj.material_slots:
        mat=slot.material
        if not mat or not mat.use_nodes:
            continue
        if projections(mat.node_tree):
            replaced.add(mat.name)
            slot.material=fallback
print('fallback',sorted(replaced),flush=True)
# Daylight sky no longer needs the unused dusk environment.
for node in s.world.node_tree.nodes:
    if node.type=='TEX_ENVIRONMENT':
        node.image=None
s['east_study_revision']=1423
s.name='Bund • eastern skyline'
s.render.filepath='//skyline.png'
bpy.context.view_layer.update()
print('sector',len(s.objects),flush=True)
bpy.data.libraries.write(str(out),{s},compress=True)
