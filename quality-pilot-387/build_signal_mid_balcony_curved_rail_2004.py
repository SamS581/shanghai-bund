"""Reversible physical front guard trial for a real source-triangulated
5.25 m curved recess. Build dark continuous rounded handrail, five cable
runs, diagonal posts and graded stone curb on actual supported deck. Existing
outer guard, terrain and all walking surfaces remain in this initial trial:
later source/occlusion tests determine whether redundant local outer guard
and opening need separate correction. No claim of as-built dimensions."""
import bpy,numpy as np,math,json,sys,hashlib
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 fit=json.loads((R/'mid-balcony-curved-rail-fit-private.json').read_text());rep=json.loads((R/'mid-balcony-curved-rail-reserve-public.json').read_text())
 assert rep['reserveMedianNativePx']<8 and rep['reserveMaximumNativePx']<14
 W=lambda p:np.array([p[0],-p[2],p[1]],np.float64)
 A,B,C=[W(fit[n]['point'])for n in ('leftCurveStart','lowerLeftCurveEnd','lowerRightEnd')]
 s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();pier=bpy.data.objects['1743 D grounded pier'];bb=np.asarray([tuple(pier.matrix_world@Vector(v))for v in pier.bound_box])
 # End point on existing source-supported stone plinth, not estimated floating start.
 D=np.array([bb[:,0].max()-.11,bb[:,1].min()+.09,A[2]],np.float64)
 # A->B S-shaped curved inward transition, tangent endpoints derived from the
 # observed adjacent D-A and B-C directions, not arbitrary ornamental shaping.
 t0=A-D;t0[2]=0;t0/=np.linalg.norm(t0);t1=C-B;t1[2]=0;t1/=np.linalg.norm(t1)
 p1=A+t0*.36;p2=B-t1*.36;p1[2]=A[2]-.03;p2[2]=B[2]+.03
 T=np.linspace(0,1,25)
 curve=np.array([(1-t)**3*A+3*(1-t)**2*t*p1+3*(1-t)*t*t*p2+t**3*B for t in T])
 line0=np.linspace(D,A,12)[:-1];line1=np.linspace(B,C,30)[1:];top=np.vstack([line0,curve,line1]);N=len(top)
 # Ground rays before adding the new fixture, from actual deck rather than guessed height.
 base=[];support=[]
 for i,p in enumerate(top):
  u=Vector((p[0],p[1],p[2]+.3));hit_floor=None
  for _ in range(25):
   hit,l,n,ix,o,ma=s.ray_cast(deps,u,Vector((0,0,-1)),distance=10)
   if not hit:break
   if n.z>.65 and ('upper path'in o.name.lower() or 'upper deck'in o.name.lower() or 'promenade'in o.name.lower()) and .5<p[2]-l.z<1.6:
    hit_floor=float(l.z);support.append(o.name);break
   u=l+Vector((0,0,-.015))
  if hit_floor is None:
   # First two samples at the existing pier may intersect its coping; floor just inside pier.
   u=Vector((p[0]-.20,p[1],p[2]+.4))
   for _ in range(25):
    hit,l,n,ix,o,ma=s.ray_cast(deps,u,Vector((0,0,-1)),distance=10)
    if not hit:break
    if n.z>.65 and 'upper path'in o.name.lower() and .5<p[2]-l.z<1.6:
     hit_floor=float(l.z);support.append(o.name);break
    u=l+Vector((0,0,-.015))
  assert hit_floor is not None,('no supported deck',i)
  base.append(hit_floor)
 base=np.asarray(base);height=top[:,2]-base;assert height.min()>.7 and height.max()<1.45
 # Clearance from calibrated source route centerline (not certification of width/collision).
 J=R.parent;Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=np.array([W(p) for p in Q['C'][52:70]])[:,:2]
 def segdist(p,a,b):
  v=b-a;return np.linalg.norm(p-(a+np.clip(np.dot(p-a,v)/max(np.dot(v,v),1e-10),0,1)*v))
 clearance=min(segdist(p[:2],a,b)for p in top for a,b in zip(cam[:-1],cam[1:]));assert clearance>1.8,clearance
 tangent=np.gradient(top,axis=0);tangent[:,2]=0;tangent/=np.linalg.norm(tangent,axis=1,keepdims=True)
 lateral=np.stack([-tangent[:,1],tangent[:,0],np.zeros(N)],axis=-1)
 mats=[bpy.data.materials['1651 inferred matte iron rail'],bpy.data.materials['1651 inferred six cable rails'],bpy.data.materials['1651 inferred retaining wall pale granite'],bpy.data.materials['1743 lighter smooth stone coping']]
 V=[];F=[];MI=[]
 def sweep(points,r,mi,n=12):
  points=np.asarray(points);st=len(V);tg=np.gradient(points,axis=0);tg/=np.linalg.norm(tg,axis=1,keepdims=True)
  for p,t in zip(points,tg):
   axis=np.array([0.,0.,1.])if abs(t[2])<.9 else np.array([1.,0.,0.]);a=np.cross(t,axis);a/=np.linalg.norm(a);b=np.cross(t,a)
   for ph in np.linspace(0,2*np.pi,n,endpoint=False):V.append(tuple(p+r*(math.cos(ph)*a+math.sin(ph)*b)))
  for k in range(len(points)-1):
   for j in range(n):F.append((st+k*n+j,st+k*n+(j+1)%n,st+(k+1)*n+(j+1)%n,st+(k+1)*n+j));MI.append(mi)
  F.append(tuple(st+j for j in range(n-1,-1,-1)));MI.append(mi);F.append(tuple(st+(len(points)-1)*n+j for j in range(n)));MI.append(mi)
 # Source stone curb rises smoothly near left plinth, falls to low curved curb.
 curbH=np.interp(np.arange(N),[0,len(line0),len(line0)+len(curve)-1,N-1],[.31,.43,.22,.21]);curbTop=base+curbH
 for i in range(N):
  center=top[i].copy();side=lateral[i]*.125
  for pp,z in ((center-side,base[i]-.006),(center+side,base[i]-.006),(center+side,curbTop[i]),(center-side,curbTop[i])):
   V.append((float(pp[0]),float(pp[1]),float(z)))
 for i in range(N-1):
  a=i*4;b=(i+1)*4
  for j in range(4):
   F.append((a+j,a+(j+1)%4,b+(j+1)%4,b+j));MI.append(3 if j==2 else 2)
 F.extend([(3,2,1,0),tuple(4*(N-1)+j for j in range(4))]);MI.extend([2,2])
 sweep(top,.038,0,16)
 for frac in (.15,.29,.43,.57,.71):
  p=top.copy();p[:,2]=curbTop+(top[:,2]-curbTop)*frac;sweep(p,.010,1,8)
 # Angled dark uprights echo the actual photographed diagonal cast profiles.
 cum=np.r_[0,np.cumsum(np.linalg.norm(np.diff(top[:,:2],axis=0),axis=1))]
 for d in np.arange(.36,cum[-1]-.02,1.05):
  j=int(np.argmin(abs(cum-d)));k=int(np.argmin(abs(cum-min(d+.16,cum[-1]))));p=top[j].copy();p[2]=curbTop[j];q=top[k].copy();q[2]-=.028;sweep(np.vstack([p,q]),.029,0,8)
 # Terminal vertical post closes initial measured end.
 p=top[-1].copy();p[2]=curbTop[-1];sweep(np.vstack([p,top[-1]]),.027,0,8)
 mesh=bpy.data.meshes.new('2004 curved source constrained front guard mesh');mesh.from_pydata(V,[],F);mesh.update();ob=bpy.data.objects.new('2004 curved mid balcony front guard diagnostic',mesh);s.collection.objects.link(ob)
 for m in mats:mesh.materials.append(m)
 mesh.polygons.foreach_set('material_index',np.asarray(MI,dtype=np.int32))
 sha=hashlib.sha256(np.asarray(V,dtype='<f4').tobytes()+np.asarray([j for f in F for j in f],dtype='<i4').tobytes()).hexdigest()
 return {'geometrySHA256':sha,'vertices':len(V),'faces':len(F),'groundRays':len(base),'supportedDeckObjects':len(set(support)),'railHeightRangeM':[float(height.min()),float(height.max())],'centerlineClearanceM':float(clearance),'sourceSpanM':rep['curvedGuardSpanM'],'entireReconstructedRailLengthM':float(cum[-1]),'oldGeometryChanged':False,'limits':'Diagnostic front guard and curb only; outer guard and solid deck retained. True physical recess requires additional validation and geometry correction. No change to navigation or claim of as-built exactness.'}
if __name__=='__main__':
 report=build();print(json.dumps(report),flush=True);(R/'mid-balcony-curved-rail-build-trial-public.json').write_text(json.dumps(report,indent=2))
 if '--save-as' in sys.argv:
  out=Path(sys.argv[sys.argv.index('--save-as')+1]);bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=False)
