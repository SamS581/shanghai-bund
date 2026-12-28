"""Measure the actual rendered physical paving deck surface, rather than the
previously hidden navigation ground. Read-only Blender ray audit."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
D=json.load(open(R/'south-native-pavement-atlas-private.json'));center=np.array(D['center']);F=np.array(D['forward']);U=np.array(D['side']);plane=np.array(D['plane']);L=float(D['length']);W=float(D['width']);x0=float(D['startAlong']);s=bpy.context.scene;s.frame_set(85);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();H,N=51,81;xs=np.linspace(x0,x0+L,N);ys=np.linspace(-W/2,W/2,H);Z=np.full((H,N),np.nan);source='1792 connected graded photographic-pattern stone deck';hits=0
for y,v in enumerate(ys):
 for x,u in enumerate(xs):
  xy=center+u*F+v*U;z=float((xy-center)@plane[:2]+plane[2]);pos=Vector((xy[0],xy[1],z+3))
  for _ in range(35):
   ok,p,n,i,o,m=s.ray_cast(deps,pos,Vector((0,0,-1)),distance=10)
   if not ok:break
   if o.name==source and n.z>.55:
    Z[y,x]=p.z;hits+=1;break
   pos=p+Vector((0,0,-.015))
assert hits>1000,hits
X,Y=np.meshgrid(xs,ys);XY=center+X[...,None]*F+Y[...,None]*U;old=(XY-center)@plane[:2]+plane[2];dz=Z-old;valid=np.isfinite(Z)
np.savez_compressed(R/'south-native-visible-deck-height-private.npz',x=xs,y=ys,height=Z,visible=valid)
print('actual deck',hits,'of',H*N,'median displacement from hidden ground',float(np.nanmedian(dz)), 'range',float(np.nanmin(dz)),float(np.nanmax(dz)),flush=True)
