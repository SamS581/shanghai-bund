"""Reversible one-bay deck/stone curb/steel rail correction; never move measured
piers, original walkway centerline, native source texture assignments, or lights."""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.loads((R/'original-corridor-fourth-refined-deck-private.json').read_text());A=json.loads((R/'original-corridor-middle-rail-bay-correction-prep-private.json').read_text())
 V=np.asarray(D['vertices']).reshape(-1,31,3);v=np.asarray(D['rail']);s=np.asarray(A['railStationSamples']);u=np.asarray(A['outwardDirections']);o=np.asarray(A['sampleOffsetM']);W=V+o[:,None,None]*u[:,None,:]*np.maximum((15-np.arange(31))/15,0)[None,:,None]**2
 assert np.array_equal(W[:,15:],V[:,15:]);prefix='2004 fourth corridor ';scene=bpy.context.scene;out=[]
 def read(ob):
  assert ob.type=='MESH' and np.allclose(np.asarray(ob.matrix_world),np.eye(4),atol=1e-7)
  a=np.empty(len(ob.data.vertices)*3,dtype=np.float32);ob.data.vertices.foreach_get('co',a);return a.reshape(-1,3)
 def replace(ob,prior,current):
  n=int(np.count_nonzero(np.linalg.norm(current-prior,axis=1)>1e-5))
  if not n:return
  assert np.isfinite(current).all() and np.max(np.linalg.norm(current-prior,axis=1))<1.51
  ob.data=ob.data.copy();ob.data.vertices.foreach_set('co',np.asarray(current,dtype=np.float32).ravel());ob.data.update()
  out.append(dict(object=ob.name,vertices=n,maxShiftM=float(np.max(np.linalg.norm(current-prior,axis=1)))))
 def deform(a):
  xy0=v[:-1,:2];dv=np.diff(v[:,:2],axis=0);dd=(dv*dv).sum(1);b=a.copy()
  # Chunked nearest rail-segment projection bounds peak memory.
  for start in range(0,len(a),512):
   z=a[start:start+512];rel=z[:,None,:2]-xy0[None];t=np.clip((rel*dv[None]).sum(-1)/np.maximum(dd,1e-10),0,1);dist=((rel-t[:,:,None]*dv[None])**2).sum(-1);i=dist.argmin(1);tt=t[np.arange(len(z)),i];offset=o[i]*(1-tt)+o[i+1]*tt;direction=u[i]*(1-tt[:,None])+u[i+1]*tt[:,None];b[start:start+len(z)]=z+offset[:,None]*direction
  return b
 p=bpy.data.objects[prefix+'corridor refined upper promenade paving'];a=read(p);assert a.shape==V.reshape(-1,3).shape and np.max(abs(a-V.reshape(-1,3)))<2e-4;replace(p,a,W.reshape(-1,3))
 p=bpy.data.objects[prefix+'corridor refined retaining skirt inferred'];a=read(p);assert np.max(abs(a[:2*len(v):2]-np.asarray(D['shore'])))<2e-4;b=a.copy();b[:2*len(v)]+=np.repeat(o[:,None]*u,2,axis=0);replace(p,a,b)
 names=(prefix+'bowed railing top and lower rails',prefix+'bowed railing horizontal tension lines',prefix+'bowed railing angled railing uprights')
 # The original builder's exact upright label is not prefixed with 'bowed'.
 names=names[:2]+(prefix+'angled railing uprights',)
 selected=list(names)+[ob.name for ob in scene.objects if ob.name.startswith(prefix+'modeled curved stone curb')]
 for name in selected:
  p=bpy.data.objects[name];a=read(p);replace(p,a,deform(a))
 assert all(x['object'] in selected or x['object'].endswith('refined upper promenade paving') or x['object'].endswith('refined retaining skirt inferred') for x in out)
 bpy.context.view_layer.update();return dict(affectedObjects=out,vertices=sum(q['vertices'] for q in out),centerlineExact=True,physicalPierAndLampObjectsUntouched=True,lightingUntouched=True,maximumOutwardCorrectionM=A['maxOutwardCorrectionM'],minimumCenterToShoreWidthM=A['minCenterToShoreWidthM'])
