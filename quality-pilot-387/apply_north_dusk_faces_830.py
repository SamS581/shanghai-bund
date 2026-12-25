"""Optional native dusk radiance on existing calibrated northern bank
upper wall and roof. One actual source per face and corroborated alpha.
Day/night and all physical geometry remain unchanged."""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'north-dusk-830';A=json.load(open(d/'bake-830-private.json'))['faces']
def B(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
src=(p/'apply_north_architecture_580.py').read_text()
part=src[src.index('def mathnode'):src.index('# Bank: world texture')]
part=part.replace('580 day north observed facade toggle','830 dusk native north facade toggle')
exec(compile(part,'native_dusk_north_projection','exec'))
def face_args(q):
 t=np.array(q['axisWorld']);n=np.array(q['normalWorld']);u0,u1=q['uBounds'];v0,v1=q['vBounds'];origin=np.array(q['originWorldM'])+t*u0+[0,v0,0];return origin,t/(u1-u0),np.array([0,1/(v1-v0),0]),n,Path(q['texture'])
def roof_args(q,east=True):
 a,b,c=[np.array(q[k]) for k in ('southCorner','northCorner','peak')];x=b-a;y=c-(a+b)/2;du,dv=np.linalg.pinv(np.stack((x,y),axis=1));nn=np.cross(x,y);nn/=np.linalg.norm(nn)
 if (east and nn[0]<0) or ((not east) and nn[2]<0):nn=-nn
 return a,du,dv,nn,Path(q['texture'])
for i in range(5):
 o=bpy.data.objects[f'landmark 177995050 part {i}']
 for j,ma in enumerate(o.data.materials):
  if not ma or not ma.use_nodes:continue
  mat=ma.copy();mat.name=f'landmark 830 bank native dusk part {i}';o.data.materials[j]=mat
  project_mat(mat,'bankEast',*face_args(A['bankEast']),.86,.85)
  # Sparse south-face coverage stays bounded with softer blend.
  project_mat(mat,'bankSouth',*face_args(A['bankSouth']),.52,.70)
o=bpy.data.objects['landmark 177998986 part 3'];ma=o.data.materials[0].copy();ma.name='landmark 830 Peace roof native dusk';o.data.materials[0]=ma
project_mat(ma,'peaceEast',*roof_args(A['peaceEast'],True),.80,.85)
project_mat(ma,'peaceSouth',*roof_args(A['peaceSouth'],False),.45,.70)
print('830 solid native dusk facade projection staged',flush=True)
