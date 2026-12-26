"""Standalone source-informed candidate. No source image pixels used."""
import numpy as np,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
REF=HERE.parent/'shanghai-118f-single-skin-candidate'
nav=np.load(REF/'shanghai-118f-nav-candidate.npz')
outer,inner=nav['outer_boundary'],nav['inner_boundary']
Y=float(nav['walk_floor_y']); TOP=546.82
class Mesh:
 def __init__(self): self.v=[];self.f=[];self.m=[];self.g=[];self.names=[];self.uv=[]
 def add(self,V,F,m,group,uv=None):
  V=np.array(V,float);F=np.array(F,int);start=len(self.v);self.v.extend(V.tolist());self.f.extend((F+start).tolist());self.m.extend([m]*len(F))
  if group not in self.names:self.names.append(group)
  self.g.extend([self.names.index(group)]*len(F));self.uv.extend(np.array(uv if uv is not None else np.zeros((len(V),2)),float).tolist())
 def box(self,p,dim,m,g,B=np.eye(3)):
  d=np.array(dim)*.5; v=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*d
  V=v@np.array(B)+p; uv=V[:,[0,2]]/1.2 if g=='hall-ceiling' else V[:,[0,2]]/2.4 if g=='hall-floor' else None
  self.add(V,[[0,3,2],[0,2,1],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5]],m,g,uv)
 def lathe(self,p,rings,m,g,B=np.eye(3),n=24):
  t=np.arange(n)*2*np.pi/n;V=[];F=[]
  for yy,rx,rz in rings:V.extend(np.c_[rx*np.cos(t),np.full(n,yy),rz*np.sin(t)])
  for j in range(len(rings)-1):
   for i in range(n):a=j*n+i;b=j*n+(i+1)%n;c=b+n;d=a+n;F.extend([[a,c,b],[a,d,c]])
  for end in [0,len(rings)-1]:
   c=len(V);V.append([0,rings[end][0],0])
   for i in range(n):
    a=end*n+i;b=end*n+(i+1)%n
    F.append([a,b,c] if end==0 else [a,c,b])
  self.add(np.asarray(V)@np.array(B)+p,F,m,g)
 def save(self,name):
  V=np.asarray(self.v);F=np.asarray(self.f);M=np.asarray(self.m);G=np.asarray(self.g);UV=np.asarray(self.uv)
  area=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)
  assert np.all(area>1e-10), min(area)
  np.savez_compressed(HERE/name,vertices=V,triangles=F,material_ids=M,group_ids=G,group_names=self.names,vertex_uv=UV)
  return {'vertices':len(V),'triangles':len(F),'materials':{str(k):int((M==k).sum()) for k in np.unique(M)},'groups':{g:int((G==i).sum()) for i,g in enumerate(self.names)}}
def frame(i,offset):
 a=(outer[i]+outer[(i+1)%144])/2;b=(inner[i]+inner[(i+1)%144])/2
 n=(b-a)/np.linalg.norm(b-a);t=np.array([-n[1],n[0]]);center=a+n*offset
 B=np.array([[t[0],0,t[1]],[0,1,0],[n[0],0,n[1]]])
 return np.r_[center[0],Y,center[1]],B
def local(p,B,xyz):return np.array(xyz)@B+p
m=Mesh()
# continuous UVs in metres / repeat length. Floor up, ceiling down.
for role,yy,mat,scale in [('floor',Y+.004,0,2.4),('ceiling',TOP-.064,1,1.2)]:
 for i in range(144):
  j=(i+1)%144;P=np.array([outer[i],outer[j],inner[j],inner[i]]);V=np.c_[P[:,0],np.full(4,yy),P[:,1]]
  F=np.array([[0,1,2],[0,2,3]])
  sign=np.cross(V[1]-V[0],V[2]-V[0])[1]
  if (sign>0)!=(role=='floor'):F=F[:,::-1]
  m.add(V,F,mat,role,(P-[1440,461])/scale)
# recessed disks: actual regular round fixtures observed, no actual sequence survey.
for i in range(1,144,4):
 for row,offset in enumerate([1.6,5.25]):
  p,B=frame(i,offset);p[1]=TOP-.075
  d=.10 if row==0 else .076
  m.lathe(p,[(-.024,d,d),(-.005,d*1.06,d*1.06),(.010,d*1.06,d*1.06)],2,'ceiling-recess',n=24)
  m.lathe(p,[(-.025,d*.76,d*.76),(-.024,d*.76,d*.76)],3,'ceiling-recess',n=24)
# optical pedestal, source shows one wide capsule head on dark pedestal. All placements approximate.
stations=[]
for i in [42,83,123]:
 p,B=frame(i,1.27);g='binocular';stations.append({'kind':g,'panel':i,'centerWorld':p.tolist(),'offsetFromGlassM':1.27,'depthM':.45})
 m.box(local(p,B,[0,.028,0]),[.30,.056,.29],4,g,B)
 m.box(local(p,B,[0,.57,0]),[.15,1.06,.17],4,g,B)
 m.lathe(local(p,B,[0,1.115,0]),[(-.08,.097,.097),(.02,.097,.097),(.06,.065,.065)],5,g,B)
 m.lathe(local(p,B,[0,1.255,0]),[(-.12,.125,.07),(-.105,.18,.115),(-.06,.205,.153),(.055,.205,.151),(.105,.18,.112),(.12,.13,.07)],5,g,B,n=36)
 # viewer-side black inset plate and paired inset lenses; dark surround is common capsule.
 m.box(local(p,B,[0,1.25,.135]),[.305,.143,.035],6,g,B)
 C=np.array([B[0],B[2],-B[1]])
 for x in [-.078,.078]:
  for zz,rr,mat in [(.161,.047,6),(.172,.031,7)]:
   m.lathe(local(p,B,[x,1.25,zz]),[(-.009,rr,rr),(.009,rr,rr)],mat,g,C,n=24)
# official touchscreen fixture category; no exact hardware UI evidence. Near core preserves window access.
for i in [15,74,115]:
 p,B=frame(i,5.97);g='touch-console';stations.append({'kind':g,'panel':i,'centerWorld':p.tolist(),'offsetFromGlassM':5.97,'depthM':.56})
 m.box(local(p,B,[0,.035,0]),[.54,.07,.44],4,g,B)
 m.box(local(p,B,[0,.51,0]),[.27,.97,.24],4,g,B)
 # 35deg tilting into centre, face points toward outward-facing visitors
 tilt=np.deg2rad(35);X=B[0];D=-B[2]*np.cos(tilt)+B[1]*np.sin(tilt);N=B[1]*np.cos(tilt)+B[2]*np.sin(tilt)
 Q=np.array([X,N,D]);c=local(p,B,[0,1.10,-.07]);m.box(c,[.56,.072,.38],6,g,Q)
 # screen outward surface, planar UV, original generated graphic not a copy.
 vv=np.array([[-.253,.037,-.164],[.253,.037,-.164],[.253,.037,.164],[-.253,.037,.164]])@Q+c
 m.add(vv,[[0,2,1],[0,3,2]],8,g,[[0,0],[1,0],[1,1],[0,1]])
# Optional supplier-evidenced disjoint modules: local frame, never integrated route.
def hall(kind):
 h=Mesh();dark=kind=='119f';W=8.8;D=5.3;H=3.25
 # front openings and rear wall are only room segment shell; open opposite side, no synthetic route.
 h.box([0,-.065,D/2],[W,.13,D],10 if dark else 11,'hall-floor')
 h.box([0,H+.045,D/2],[W,.09,D],12,'hall-ceiling')
 for x in [-4.4,4.4]:h.box([x,H/2,D/2],[.12,H,D],13 if dark else 14,'hall-side')
 doors=[-2.65,0,2.65];edges=[-W/2]+[x+s for x in doors for s in [-.65,.65]]+[W/2]
 for a,b in zip(edges[::2],edges[1::2]):h.box([(a+b)/2,H/2,0],[b-a,H,.12],13 if dark else 14,'elevator-wall')
 for k,x in enumerate(doors):
  # metallic door frame surrounds 1.10m opening; not as-built dimensions
  for xx in [x-.6,x+.6]:h.box([xx,1.15,.075],[.10,2.30,.17],5,'portal')
  h.box([x,2.32,.075],[1.30,.17,.17],5,'portal')
  h.box([x,(H+2.405)/2,0],[1.30,H-2.405,.13],13 if dark else 14,'elevator-wall')
  if dark or k!=1:
   for s in [-1,1]:h.box([x+s*.278,1.10,.05],[.548,2.20,.12],5,'doors')
  else: # B2 supplier photographed central open cabin; sealed interior only.
   h.box([0,-.05,-.85],[1.12,.10,1.7],11,'bounded-cabin')
   for xx in [-.58,.58]:h.box([xx,1.14,-.85],[.09,2.28,1.7],15,'bounded-cabin')
   h.box([0,1.14,-1.7],[1.18,2.28,.10],15,'bounded-cabin')
   h.box([0,2.28,-.85],[1.18,.07,1.7],15,'bounded-cabin')
   h.box([0,2.235,-.86],[.83,.02,1.12],16,'cabin-ceiling-display')
 # wall panel instances with simple procedural material. Original motif not photo-derived artwork.
 for a,b in zip(edges[::2],edges[1::2]):
  x=(a+b)/2;w=b-a-.045
  if w>.11:
   P=np.array([[x-w/2,.03,.071],[x+w/2,.03,.071],[x+w/2,H-.06,.071],[x-w/2,H-.06,.071]])
   h.add(P,[[0,1,2],[0,2,3]],13 if dark else 14,'wall-finish',[[0,0],[w,0],[w,H],[0,H]])
 for x in [-3.2,-1.6,0,1.6,3.2]:
  for z in [1.05,3.9]:
   h.lathe(np.array([x,H-.03,z]),[(-.032,.108,.108),(.01,.115,.115)],2,'ceiling-recess')
   h.lathe(np.array([x,H-.063,z]),[(-.002,.083,.083),(.001,.083,.083)],3,'ceiling-recess')
 return h
stats=m.save('gallery-fixture-mesh.npz')
hs={k:hall(k).save(k+'-local-module.npz') for k in ['b2','119f']}
(HERE/'geometry-public.json').write_text(json.dumps({'gallery':stats,'separateLocalModules':hs,'stations':stations,'floorY':Y,'ceilingY':TOP,'coordinates':'world x east y up z south; Blender x,-z,y. Hall local metres only, unregistered.','keepExistingGalleryMaterials':[0,1,2,3,4,5,6],'hideOldMaterials':[7,8,9],'sourceLimits':'Ceiling type and fixture shape visible historically. Exact station counts/locations, repetitions and hall dimensions are estimates; no certified 118F public floor plan or exact B2/119F connection. Do not insert modules into 118F core.'},indent=2))
