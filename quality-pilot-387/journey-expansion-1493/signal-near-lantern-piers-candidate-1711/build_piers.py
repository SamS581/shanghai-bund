from pathlib import Path
import numpy as np,json
P=Path(__file__).resolve().parent
models=json.load(open(P/'fit-piers-public.json'))
mats=[
 {'id':0,'name':'authored neutral gray weathered granite','baseColor':[.32,.328,.31],'roughness':.83,'metallic':0.},
 {'id':1,'name':'authored slightly darker lower stone','baseColor':[.30,.31,.293],'roughness':.86,'metallic':0.},
 {'id':2,'name':'authored subtle recessed stone mortar','baseColor':[.20,.21,.195],'roughness':.91,'metallic':0.}]
def build(label):
 d=models[label];x,z,y,h,w,q,angle=d['parameters'];a=np.array([np.sin(angle),0,np.cos(angle)]);n=np.array([-a[2],0,a[0]]);center=np.array([x,0,z]);V=[];F=[];M=[];UV=[]
 def block(s0,s1,n0,n1,y0,y1,mat):
  v=np.array([center+s*a+b*n+[0,r,0] for r in [y0,y1] for s,b in [(s0,n0),(s1,n0),(s1,n1),(s0,n1)]])
  f=np.array([(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)])
  vol=np.einsum('ij,ij->i', (v-v.mean(0))[f[:,0]], np.cross((v-v.mean(0))[f[:,1]],(v-v.mean(0))[f[:,2]])).sum()/6
  if vol<0:f=f[:,::-1]
  assert abs(vol)>1e-9
  for t in f:
   vv=v[t];nor=np.cross(vv[1]-vv[0],vv[2]-vv[0]);nor/=np.linalg.norm(nor)
   UV.append(np.column_stack((vv@a,vv@n if abs(nor[1])>.5 else vv[:,1])) if abs(nor@n)>.5 or abs(nor[1])>.5 else np.column_stack((vv@n,vv[:,1])))
  F.extend(f+len(V));V.extend(v);M.extend([mat]*len(f))
 if label=='B':
  # Source 54/55 clearly show horizontal joint and vertical panel junction; 
  # actual seam thickness/stone finish inferred, no removal of support at edges.
  mid=y-h*.44;eps=.003
  block(-w+eps,w-eps,-q+eps,q-eps,mid-eps,mid+eps,2)
  block(-eps,eps,-q+eps,q-eps,mid+eps,y-eps,2)
  block(-w,w,-q,q,y-h,mid-eps,1)
  for lo,hi in [(-w,-eps),(eps,w)]:
   block(lo,hi,-q,q,mid+eps,y,0)
 else: block(-w,w,-q,q,y-h,y,0)
 V=np.array(V,np.float32);F=np.array(F,np.int32);M=np.array(M,np.int16);UV=np.array(UV,np.float32)
 area=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)
 assert np.min(area)>1e-8 and len(F)==len(M)==len(UV)
 # Exact fitted rectangular envelope; no extension beyond the measured footprint.
 name=f'near-lantern-{label}-stone-pier-candidate.npz'
 np.savez_compressed(P/name,V=V,F=F,M=M,UV=UV)
 return {'mesh':name,'triangles':len(F),'boundsXYZ':[V.min(0).tolist(),V.max(0).tolist()],'topY':y,'bottomY':y-h,'heightM':h,'widthM':2*w,'depthM':2*q,'scope':'bounded stone pier only; no new railing or ground'}
out={k:build(k)for k in ('A','B')}
(P/'materials-public.json').write_text(json.dumps({'materials':mats,'note':'Authored physical stone color and roughness, no source pixels.'},indent=2))
(P/'pier-candidates-public.json').write_text(json.dumps(out,indent=2))
print(out)
