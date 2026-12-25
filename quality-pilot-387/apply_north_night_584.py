"""Add 2025 true nightly north-facade radiance to corrected geometry. Bank's
hip roof is inferred from one calibrated long view over multiview-measured
cornice, not fully measured. Day appearance unchanged apart from roof shape."""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';out=p/'north-night-583';A=json.load(open(out/'bake-report-private.json'));D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'));P=lambda k:np.array(D[k]['worldM'])
def B(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
# Reuse exactly the validated world-space projection math of previous candidate.
# Only the node name and mode toggle differ; do not re-run geometry changes.
src=(p/'apply_north_architecture_580.py').read_text();part=src[src.index('def mathnode'):src.index('# Bank: world texture')]
part=part.replace("'580 day north observed facade toggle'","'584 night north observed facade toggle'")
exec(compile(part,'north_night_projection','exec'))
def face_args(q):
 t=np.array(q['axisWorld']);n=np.array(q['normalWorld']);u0,u1=q['uBounds'];v0,v1=q['vBounds'];origin=np.array(q['originWorldM'])+t*u0+[0,v0,0];return origin,t/(u1-u0),np.array([0,1/(v1-v0),0]),n,Path(q['texture'])
def roof_args(q,east=True):
 a,b,c=[np.array(q[k]) for k in ('southCorner','northCorner','peak')];x=b-a;y=c-(a+b)/2;du,dv=np.linalg.pinv(np.stack((x,y),axis=1));nn=np.cross(x,y);nn/=np.linalg.norm(nn)
 if (east and nn[0]<0) or (not east and nn[2]<0):nn=-nn
 return a,du,dv,nn,Path(q['texture'])
rows=[]
for i in range(5):
 o=bpy.data.objects[f'landmark 177995050 part {i}']
 for j,ma in enumerate(o.data.materials):
  if not ma or not ma.use_nodes:continue
  # Materials must retain landmark prefix for the prior night image/lighting
  # resolver. The 580 day-only mix remains disabled at night.
  mat=ma.copy();mat.name=f'landmark 580 bank 584 night dual upper part {i}';o.data.materials[j]=mat
  for key in ['bankEast','bankSouth']:project_mat(mat,key,*face_args(A[key]),.82,.95)
  # two toggle nodes get Blender suffix; both toggled via mode hook
  rows.append(o.name)
o=bpy.data.objects['landmark 177998986 part 3'];ma=o.data.materials[0].copy();ma.name='landmark 580 Peace roof 584 night dual';o.data.materials[0]=ma
for key,east in [('peaceEast',True),('peaceSouth',False)]:project_mat(ma,key,*roof_args(A[key],east),.90,.88)
# Measured roof cornice corners, inferred fourth and central hip extent.
a=P('bankChinaEastRoofSouthCorner');b=P('bankChinaEastRoofNorthCorner');c=P('bankChinaSouthRoofWestCorner');t=b-a;t[1]=0;t/=np.linalg.norm(t);n=np.array([-t[2],0,t[0]]);depth=-np.dot(c-a,n);corners=np.array([a,b,b-n*depth,a-n*depth]);center=corners.mean(0);eave=float(np.mean([a[1],b[1],c[1]]))
ma=bpy.data.materials.new('584 Bank roof dark tiles and observed night green illumination');ma.use_nodes=True;N=ma.node_tree.nodes;L=ma.node_tree.links;bs=N.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.095,.096,.080,1);bs.inputs['Roughness'].default_value=.72
geo=N.new('ShaderNodeNewGeometry');sep=N.new('ShaderNodeSeparateXYZ');L.new(geo.outputs['Position'],sep.inputs[0]);q=N.new('ShaderNodeMapRange');q.inputs['From Min'].default_value=eave;q.inputs['From Max'].default_value=64.6;q.inputs['To Min'].default_value=.7;q.inputs['To Max'].default_value=.18;L.new(sep.outputs['Z'],q.inputs['Value']);v=N.new('ShaderNodeValue');v.name='584 Bank hip roof night illumination';v.outputs[0].default_value=0.;m=N.new('ShaderNodeMath');m.operation='MULTIPLY';L.new(q.outputs[0],m.inputs[0]);L.new(v.outputs[0],m.inputs[1]);bs.inputs['Emission Color'].default_value=(.12,.42,.12,1);L.new(m.outputs[0],bs.inputs['Emission Strength'])
VV=[]
for y,scale in [(eave,.95),(63.4,.14),(64.6,.065)]:
 P0=center+(corners-center)*scale;P0[:,1]=y;VV.extend(P0)
F=[]
for i in range(2):
 for j in range(4):F.append((4*i+j,4*i+(j+1)%4,4*(i+1)+(j+1)%4,4*(i+1)+j))
F.append(tuple(range(8,12)))
me=bpy.data.meshes.new('584 inferred hip roof and central cap');me.from_pydata([B(x) for x in VV],[],F);me.update();o=bpy.data.objects.new('584 Bank low hipped roof over measured cornice',me);bpy.context.collection.objects.link(o);me.materials.append(ma);o.pass_index=28
(out/'scene-report-private.json').write_text(json.dumps({'bankProjectedObjects':rows,'roofPeakY':64.6,'eaveY':eave,'limits':'Observed night radiance on masked measured approximate faces; single-photo inferred low roof/cap and green lighting. Not selected until actual paired night render. Day geometry only adds roof hidden from near views where appropriate.'},indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-584-north-night-candidate.blend'))
