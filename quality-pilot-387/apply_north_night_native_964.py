"""2026 fixed native night façade and Peace roof texture candidate. Keep
geometry unchanged and prior material fallback where source masks are absent."""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'night-new-960';A=json.load(open(p/'north-facades-578/bake-report-private.json'));R=json.load(open(d/'peace-roof-963-public.json'))
assert json.load(open(d/'bank-east-962-public.json'))['accepted']
def B(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
s=(p/'apply_north_architecture_580.py').read_text();src=s[s.index('def mathnode'):s.index('# Bank: world texture')].replace("'580 day north observed facade toggle'","'584 night north observed facade toggle'")
exec(compile(src,'north_native_964_projection','exec'))
bank=A['bank'];t=np.array(bank['axisWorld']);n=np.array(bank['normalWorld']);u0,u1=bank['uBounds'];v0,v1=bank['vBounds'];origin=np.array(bank['originWorldM'])+t*u0+[0,v0,0];axis=t/(u1-u0);up=np.array([0,1/(v1-v0),0])
mats=[]
for i in range(5):
 o=bpy.data.objects[f'landmark 177995050 part {i}']
 for j,ma in enumerate(o.data.materials):
  if not ma or not ma.use_nodes:continue
  ma=ma.copy();ma.name=f'landmark 580 Bank 964 actual 2026 night part {i}';o.data.materials[j]=ma
  project_mat(ma,'bank962',origin,axis,up,n,d/'bank-east-night-962-rgba.png',.97,1.0)
  mats.append(ma.name)
roof=bpy.data.objects['landmark 177998986 part 3'];ma=roof.data.materials[0].copy();ma.name='landmark 580 Peace 964 native 2026 night roof';roof.data.materials[0]=ma
for kind,face in R['faces'].items():
 a,b,c=[np.array(face[k]) for k in ('southCorner','northCorner','peak')];x=b-a;y=c-(a+b)/2;du,dv=np.linalg.pinv(np.stack([x,y],axis=1));nn=np.cross(x,y);nn/=np.linalg.norm(nn)
 if (kind=='east' and nn[0]<0) or (kind=='north' and nn[2]>0):nn=-nn
 project_mat(ma,kind,a,du,dv,nn,Path(face['texture']),.98,.85)
print('964 materials',mats,roof.name,flush=True)
