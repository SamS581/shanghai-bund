"""Reopen selected visual night street-light scene; verify the three source
centers are retained and prior inferred local lights restored."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;p=json.load(open(O/'road-warm-light-fit-private.json'));r=json.load(open(O/'road-warm-night-refined-public.json'));names=['1983 '+k+' inferred physical warm pool'for k in p];dist=[]
for k,n in zip(p,names):
 ob=s.objects[n];assert ob.type=='LIGHT'and ob.data.energy==820 and not ob.hide_render
 x,y,z=p[k]['position'];d=(ob.location-Vector((x,-z,y-.105))).length;assert d<.001;dist.append(d)
assert all(not s.objects[n].hide_render for n in r['restoredPriorGenericPools'])
out={'sourceCentersVerified':len(names),'maxLightCenterDifferenceM':max(dist),'allPriorPoolsRestored':True,'sourcePhotometryMeasured':False}
(O/'road-warm-night-reopen-public.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
