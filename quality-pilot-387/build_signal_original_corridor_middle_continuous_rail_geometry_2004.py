"""Reversible source-qualified cross-seam bow; strict mesh topology gate.
No measured piers/lamps, prior CP1285 bay, deck centerline, lighting or materials
are altered. The second candidate whose existing mesh inverted is excluded.
"""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 A=json.loads((R/'original-corridor-middle-continuous-rail-geometry-prep-private.json').read_text());assert A['selected']['qualified'] and not A['rejected']['qualified'];results=[];seams=[]
 for reg,Q in A['selected']['regions'].items():
  if not Q['affectedSections']:continue
  D=json.loads((R/f'original-corridor-{reg}-refined-deck-private.json').read_text());v=np.asarray(D['rail']);o=np.asarray(Q['offsetM']);u=np.asarray(Q['outward']);V=np.asarray(D['vertices']).reshape(-1,31,3);prefix=f'2004 {reg} corridor ';selected=[]
  def read(ob):
   assert ob.type=='MESH' and np.allclose(np.asarray(ob.matrix_world),np.eye(4),atol=1e-7);a=np.empty(len(ob.data.vertices)*3,dtype=np.float32);ob.data.vertices.foreach_get('co',a);return a.reshape(-1,3)
  def replace(ob,a,b):
   n=int(np.sum(np.linalg.norm(b-a,axis=1)>1.e-5))
   if not n:return
   assert np.isfinite(b).all() and np.max(np.linalg.norm(b-a,axis=1))<1.02
   ob.data=ob.data.copy();ob.data.vertices.foreach_set('co',np.asarray(b,dtype=np.float32).ravel());ob.data.update();selected.append(dict(object=ob.name,vertices=n,maxShiftM=float(np.max(np.linalg.norm(b-a,axis=1)))))
  ob=bpy.data.objects[prefix+'corridor refined upper promenade paving'];a=read(ob);C=a.reshape(-1,31,3);assert np.max(abs(C[:,15:]-V[:,15:]))<2.e-4 and np.max(abs(C[o!=0]-V[o!=0]))<2.e-4
  W=C+o[:,None,None]*u[:,None,:]*np.maximum((15-np.arange(31))/15,0)[None,:,None]**2;assert np.array_equal(W[:,15:],C[:,15:]) and np.array_equal(W[:,:,2],C[:,:,2]);replace(ob,a,W.reshape(-1,3));seams.append(W[-1]if reg=='third'else W[0])
  ob=bpy.data.objects[prefix+'corridor refined retaining skirt inferred'];a=read(ob);b=a.copy();b[:2*len(v)]+=np.repeat(o[:,None]*u,2,axis=0)
  # New curve crosses regional boundary: end-cap shore vertices must follow it
  # as well, without touching inland side or adjacent physical region.
  for i,off in ((0,o[0]),(-1,o[-1])):
   start=4*len(v)+(0 if i==0 else 4);b[start:start+2]+=off*u[i]
  replace(ob,a,b)
  def deform(a):
   b=a.copy();xy=v[:-1,:2];dv=np.diff(v[:,:2],axis=0);dd=(dv*dv).sum(1)
   for start in range(0,len(a),512):
    z=a[start:start+512];d=z[:,None,:2]-xy[None];t=np.clip((d*dv[None]).sum(-1)/np.maximum(dd,1.e-10),0,1);i=((d-t[:,:,None]*dv[None])**2).sum(-1).argmin(1);tt=t[np.arange(len(z)),i];offset=o[i]*(1-tt)+o[i+1]*tt;direction=u[i]*(1-tt[:,None])+u[i+1]*tt[:,None];b[start:start+len(z)]=z+offset[:,None]*direction
   return b
  names=[prefix+n for n in ('bowed railing top and lower rails','bowed railing horizontal tension lines','angled railing uprights')]+[q.name for q in bpy.context.scene.objects if q.name.startswith(prefix+'modeled curved stone curb')]
  for name in names:
   ob=bpy.data.objects[name];a=read(ob);replace(ob,a,deform(a))
  results.append(dict(region=reg,changedObjects=selected,vertices=sum(q['vertices']for q in selected),minimumSignedAreaRatio=Q['minSignedAreaRatio'],minCenterToShoreWidthM=Q['minimumCenterToShoreWidthM']))
 assert len(seams)==2;seam=float(np.max(np.linalg.norm(seams[0]-seams[1],axis=-1)));assert seam<2.e-4;bpy.context.view_layer.update()
 return dict(regions=results,actualDeckSeamM=seam,preservedCenterline=True,preservedTruePiersLampsAndLighting=True,limits='Only safe first cross-seam source-qualified bow. Second failed face orientation and is not applied.')
