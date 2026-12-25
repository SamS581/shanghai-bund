"""Reversible replacement of the former CP471/474 south spire proxy
with CP621/985 source-grounded geometry, after 987 identified exact
occluding object. The older object is not deleted; all neighboring
mapped podiums stay untouched."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/south-finance-981'
r=json.load(open(p/'visibility-987-base-public.json'));q=json.load(open(p/'visibility-987-candidate-public.json'));name='solid south spire measured crown 474'
assert r['objectCounts'][name]>=80 and q['objectCounts'][name]==r['objectCounts'][name]
old=bpy.data.objects[name];assert old.type=='MESH'
assert len([o for o in bpy.data.objects if o.get('985 candidate')])>5
bb=np.array([old.matrix_world@Vector(v) for v in old.bound_box]);oldAxis=np.array([bb[:,0].mean(),-bb[:,1].mean()])
fit=json.load(open(p/'crown-profile-983-public.json'));newAxis=np.array(fit['crownCenterXZ'])
# Exact CP471 model center and height from prior public committed source,
# only this single isolated mesh is replaced. Neighbor geometry untouched.
assert np.linalg.norm(oldAxis-[170.76717906699994,612.0340856462221])<.25
def hide():
 old.hide_render=True;old.hide_viewport=True
hide();prev=bpy.app.driver_namespace['apply_selected_923']
def mode994(mode):
 prev(mode);hide()
bpy.app.driver_namespace['apply_selected_923']=mode994
rep={'oldObject':name,'priorCheckpoint':471,'olderCenterXZ':oldAxis.tolist(),'candidateCenterXZ':newAxis.tolist(),'horizontalCenterShiftM':float(np.linalg.norm(newAxis-oldAxis)),'priorHighestRayHits':r['objectCounts'][name],'candidateBeforeReplacementHits':q['objectCounts'][name],'disposition':'reversible hide of exact prior isolated proxy, neighboring mapped objects unaffected','limits':'Same landmark documented in prior checkpoint; newer measured shape/facade is candidate until actual independent render verified.'}
(p/'replacement-994-public.json').write_text(json.dumps(rep,indent=2));print('994',rep,flush=True)
