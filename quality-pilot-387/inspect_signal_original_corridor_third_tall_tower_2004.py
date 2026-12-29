"""Inspect current physical scene objects and source-aligned rays before
making (or rejecting) a far skyline correction. Private geometry audit."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def inspect():
 s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();C={q['row']:q for q in json.load(open(R/'original-corridor-third-north-training-cameras-private.json'))};M=json.load(open(R/'original-corridor-third-tall-tower-marks-private.json'));hits=[]
 for i in M['train']+M['reserved']:
  q=C[i];marks=np.asarray(M['points'][str(i)]);u=(marks[0,0]+marks[1,0])/2;v=(marks[0,1]+marks[1,1])/2;A=np.asarray(q['cameraFrame']);origin=np.asarray(q['cameraLocalM'])[[0,2,1]]*[1,-1,1]
  for dx in (-15,-8,0,8,15):
   for dy in (5,17,32,48,64,85,110):
    uv=np.array([u+dx,v+dy]);ray=np.r_[(uv-q['principal'])/q['focalPx'],1.]@A;ray=ray[[0,2,1]]*[1,-1,1];ray/=np.linalg.norm(ray);ok,p,n,ix,obj,M0=s.ray_cast(deps,Vector(origin),Vector(ray),distance=4000)
    if ok:
     mat=None
     try:mat=obj.data.materials[obj.data.polygons[ix].material_index].name
     except Exception:pass
     hits.append(dict(row=i,pixel=uv.tolist(),hitObject=obj.name,face=ix,point=list(p),material=mat))
 # Most frequent source-image ray hits may be a batched physical proxy; bounds
 # of object or its connected components must be checked separately.
 counts={}
 for h in hits:
  k=h['hitObject'];counts[k]=counts.get(k,0)+1
 result=dict(hits=hits,counts=counts);(R/'original-corridor-third-tall-tower-scene-audit-private.json').write_text(json.dumps(result,indent=2));print('North tower source-ray hit counts',counts,flush=True);return result
if __name__=='__main__':inspect()
