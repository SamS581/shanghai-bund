"""Apply the training-only, root-preserving vertical crown compression.
No branch/leaf deletion or movement of trunks below the fitted anchor.
Save a separate trial for exact independent renders."""
from pathlib import Path
import bpy,numpy as np,json,hashlib,sys
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;mode=sys.argv[-1];fit=json.loads((R/'northern-canopy-height-fit-strict-private.json').read_text());rep=[]
for name,a in fit.items():
 if abs(a['scale']-1)<1e-8:continue
 for n in (name,name.replace(' leaves',' branches')):
  o=s.objects[n];m=o.data
  if m.users>1:o.data=m.copy();m=o.data
  P=np.empty(len(m.vertices)*3,dtype=np.float32);m.vertices.foreach_get('co',P);P=P.reshape(-1,3);M=np.asarray(o.matrix_world,dtype=np.float64);b=P@M[:3,:3].T+M[:3,3];old=b[:,2].copy();b[:,2]=np.minimum(old,a['anchorZ'])+np.maximum(old-a['anchorZ'],0)*a['scale'];inv=np.asarray(o.matrix_world.inverted(),dtype=np.float64);new=(b@inv[:3,:3].T+inv[:3,3]).astype('float32');m.vertices.foreach_set('co',new.ravel());m.update()
  rep.append({'object':n,'vertices':len(P),'scale':a['scale'],'maxHeightReductionM':float(np.max(old-b[:,2])),'worldVertexSHA256':hashlib.sha256(b.astype('float32').tobytes()).hexdigest()})
bpy.context.view_layer.update()
(R/f'northern-canopy-height-{mode}-strict-trial-public.json').write_text(json.dumps({'limits':'Training-only geographic canopy adjustment trial; rooted lower trunks and scene materials unchanged. Compare reserved source renders before adoption.','objects':rep},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-northern-canopy-height-1996-strict-trial.blend'));print(rep,flush=True)
