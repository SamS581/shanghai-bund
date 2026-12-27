"""Synchronize optional visitor root scales exactly across lighting modes (default remains off)."""
import bpy,json,numpy as np,sys,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-visitor-grounding-1862';mode=sys.argv[-1];assert mode in ('day','night')
s=bpy.context.scene;pop=bpy.data.collections['1862 optional locally density matched visitors'];deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck']
pop.hide_render=False;pop.hide_viewport=False;bpy.context.view_layer.update()
dusk=json.load(open(O/'dusk-grounding-public.json'));rep=json.load(open(O/f'{mode}-grounding-public.json'));assets={q['index']:q for q in dusk['optional']}
def low(ob):
 col=ob.instance_collection
 vs=[ob.matrix_world@(o.matrix_world@Vector(v)-col.instance_offset)for o in col.all_objects if o.type=='MESH' and not o.hide_render for v in o.bound_box]
 return min(v.z for v in vs)
for q in rep['optional']:
 d=assets[q['index']];ob=bpy.data.objects[f"1862 optional anonymous visitor {q['index']:02}"];assert d['asset']==q['asset']==ob.instance_collection.name and d['XZ']==q['XZ']
 ob.scale=d['scale'];ob.location=(d['rootXYZ'][0],-d['rootXYZ'][2],d['rootXYZ'][1]);ob.rotation_euler=(0,0,d['rotationZ']);q['scale']=list(ob.scale)
bpy.context.view_layer.update()
for q in rep['optional']:
 d=assets[q['index']];ob=bpy.data.objects[f"1862 optional anonymous visitor {q['index']:02}"];assert q['scale']==d['scale'];x,z=d['XZ'];iv=deck.matrix_world.inverted();ok,hit,no,ix=deck.ray_cast(iv@Vector((x,-z,9)),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;gy=float((deck.matrix_world@hit).z);gap=low(ob)-gy;assert abs(gap-.009)<1e-5,(ob.name,gap);q['footGapM']=float(gap)
# Verify exact world transforms against dusk manifest. Deck height from unchanged audit; foot low matches original calibrated root.
rep['optionalScaleSynchronizedExactly']=True
pop.hide_render=False;pop.hide_viewport=False;bpy.context.view_layer.update();s.cycles.samples=32;s.cycles.use_denoising=False;s.render.filepath=str(O/f'{mode}-with-optional.png');t=time.time();bpy.ops.render.render(write_still=True);rep['scaleSyncViewSeconds']=time.time()-t
pop.hide_render=True;pop.hide_viewport=True;bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-grounded-visitors-1862.blend'));(O/f'{mode}-grounding-public.json').write_text(json.dumps(rep,indent=2))
