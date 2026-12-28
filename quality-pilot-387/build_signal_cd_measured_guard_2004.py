"""Reversible 3D source-constrained C-D guard candidate. Structural appearance,
not engineering or safety certification. Leave inferred outer rail/deck intact
until adjacent original contour is validated; never select a duplicate edge."""
import bpy,numpy as np,math,json,hashlib,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 fit=json.loads((R/'cd-straight-guard-supported-line-fit-private.json').read_text())
 audit=json.loads((R/'cd-straight-guard-connected-receiver-private.json').read_text())
 W=lambda p:np.array([p[0],-p[2],p[1]],np.float64)
 a,b=[W(q) for q in fit['approxAttachmentPoints']]
 reserve=np.array(fit['perpendicularNativePx']['reserve']);assert np.median(reserve)<5 and reserve.max()<12
 # End tube is attached to actual reconstructed pier bounds; endpoints remain
 # within 5cm of source fit, except physical short attachment at the first pier.
 top=np.linspace(a,b,45);s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
 base=[]
 for p in top:
  loc=Vector((p[0],p[1],p[2]+2));z=None
  for _ in range(25):
   ok,l,n,i,o,mat=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
   if not ok:break
   if n.z>.65 and ('upper path' in o.name.lower()) and .5<p[2]-l.z<1.6:z=float(l.z);break
   loc=l+Vector((0,0,-.015))
  assert z is not None, 'Unsupported ground'
  base.append(z)
 base=np.array(base);heights=top[:,2]-base;assert heights.min()>.7 and heights.max()<1.6
 axis=b-a;axis[2]=0;L=np.linalg.norm(axis);axis/=L;lat=np.array([-axis[1],axis[0],0.])
 C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs=np.array([W(p) for p in C[49:66]])[:,:2]
 def seg(p,a,b):
  v=b-a;return np.linalg.norm(p-(a+np.clip(np.dot(p-a,v)/max(np.dot(v,v),1e-10),0,1)*v))
 clearance=min(seg(p[:2],q,r) for p in top for q,r in zip(cs[:-1],cs[1:]));assert clearance>1.8
 mats=[bpy.data.materials['1651 inferred matte iron rail'],bpy.data.materials['1651 inferred six cable rails'],bpy.data.materials['1651 inferred retaining wall pale granite'],bpy.data.materials['1743 lighter smooth stone coping']]
 V=[];F=[];MI=[]
 def sweep(points,r,mi,n=12):
  pts=np.array(points);st=len(V);tg=np.gradient(pts,axis=0);tg/=np.linalg.norm(tg,axis=1,keepdims=True)
  for p,t in zip(pts,tg):
   x=np.cross(t,[0,0,1] if abs(t[2])<.9 else [1,0,0]);x/=np.linalg.norm(x);y=np.cross(t,x)
   for ph in np.linspace(0,2*np.pi,n,endpoint=False):V.append(tuple(p+r*(math.cos(ph)*x+math.sin(ph)*y)))
  for k in range(len(pts)-1):
   for j in range(n):F.append((st+k*n+j,st+k*n+(j+1)%n,st+(k+1)*n+(j+1)%n,st+(k+1)*n+j));MI.append(mi)
  F.extend([tuple(st+j for j in range(n-1,-1,-1)),tuple(st+(len(pts)-1)*n+j for j in range(n))]);MI.extend([mi,mi])
 # Low raised source-like curb; source photographs show gray stone with black
 # sloping posts and parallel horizontal thin bars. Curb depth/profile inferred.
 h=.14;curb=base+h
 for p,z in zip(top,base):
  for q,k in [(p-lat*.12,z-.006),(p+lat*.12,z-.006),(p+lat*.12,z+h),(p-lat*.12,z+h)]:V.append((float(q[0]),float(q[1]),float(k)))
 for i in range(len(top)-1):
  for j in range(4):F.append((4*i+j,4*i+(j+1)%4,4*(i+1)+(j+1)%4,4*(i+1)+j));MI.append(3 if j==2 else 2)
 F.extend([(3,2,1,0),tuple(4*(len(top)-1)+j for j in range(4))]);MI.extend([2,2])
 sweep(top,.035,0,16)
 for frac in (.17,.29,.41,.53,.65,.77):
  p=top.copy();p[:,2]=curb+(top[:,2]-curb)*frac;sweep(p,.0085,1,8)
 for x in np.arange(.5,L-.15,1.30):
  i=int(round(x/L*(len(top)-1)));j=min(i+1,len(top)-1);p=top[i].copy();p[2]=curb[i];q=top[j].copy();q[2]-=.025;sweep([p,q],.027,0,8)
 # source C and D stone piers already exist: retain their geometry untouched.
 me=bpy.data.meshes.new('2004 source constrained straight mid guard');me.from_pydata(V,[],F);me.update();ob=bpy.data.objects.new('2004 C-D measured straight guard diagnostic',me);s.collection.objects.link(ob)
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',np.array(MI,dtype=np.int32))
 sha=hashlib.sha256(np.asarray(V,dtype='<f4').tobytes()+np.asarray([j for f in F for j in f],dtype='<i4').tobytes()).hexdigest()
 return dict(geometrySHA256=sha,vertices=len(V),faces=len(F),groundRays=len(base),heightRangeM=[float(heights.min()),float(heights.max())],centerlineClearanceM=float(clearance),spanM=float(L),reserveLineMedianPx=float(np.median(reserve)),reserveLineMaximumPx=float(reserve.max()),oldGuardRetained=True,limits='Diagnostic only. Existing outer guard and deck remain; duplicate visible geometry must be resolved before selection. Profile and ground edge inferred; no as-built dimensions claimed.')
if __name__=='__main__':
 report=build();print(json.dumps(report),flush=True);(R/'cd-straight-guard-trial-public.json').write_text(json.dumps(report,indent=2))
