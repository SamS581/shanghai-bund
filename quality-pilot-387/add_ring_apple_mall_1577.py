"""Imported candidate Apple glass court and mapped Super Brand Mall
facade for the Pudong ring-only scene. Preserve prior Bund source.
Use calibrated source appearance only where explicitly gated; dynamic
display art absent. Night lighting is illustrative."""
import bpy,bmesh,numpy as np,json,math
from pathlib import Path
from mathutils import Vector
J=p/'journey-expansion-1493';AD=J/'apple-pudong-physical-candidate';ap=json.load(open(AD/'apple-pudong-public.json'));aa=np.load(AD/'apple-pudong-mesh.npz');court=np.array(ap['terrainCutRequired']['courtPolygonXZ']);center=np.array(ap['centerXZ'])
# Exactly one mapped underground court proxy was mistakenly extruded
# into an aboveground building. Disable original only in new view.
removed=[]
for o0 in bpy.data.objects:
 if o0.name.startswith(('solid east context 255624910','solid east context 40779113')):
  o0.hide_render=True;removed.append(o0.name)
# Clip actual shared candidate terrain in the court and access notch.
# Convex polygon difference, all affected horizontal triangles, preserve
# all exterior triangles and material slots. No edits saved to base.
def cross2(a,b):return float(a[0]*b[1]-a[1]*b[0])
def clip_side(poly,a,b,inside=True):
 if len(poly)<3:return []
 re=[];d=b-a
 def val(q):return cross2(d,q[:2]-a)
 for i,x in enumerate(poly):
  y=poly[(i+1)%len(poly)];vx=val(x);vy=val(y);ix=vx>=-1.e-8 if inside else vx<=1.e-8;iy=vy>=-1.e-8 if inside else vy<=1.e-8
  if ix:re.append(x)
  if ix!=iy:re.append(x+(y-x)*(vx/(vx-vy)))
 return re
def subtract(poly,bound):
 if np.sum(bound[:,0]*np.roll(bound[:,1],-1)-bound[:,1]*np.roll(bound[:,0],-1))<0:bound=bound[::-1]
 remains=poly;out=[]
 for a,b in zip(bound,np.roll(bound,-1,axis=0)):
  if len(remains)<3:break
  outside=clip_side(remains,a,b,False);remain=clip_side(remains,a,b,True)
  if len(outside)>=3:out.append(outside)
  remains=remain
 return out,remains
# Stair notch approximated from reported centerline + width; only outside
# the circle along actual provisional mapped step line.
ep=np.array(ap['terrainCutRequired']['stepEndpointsXZ']);d=ep[1]-ep[0];d/=np.linalg.norm(d);n=np.array([-d[1],d[0]])*ap['terrainCutRequired']['stepWidthEstimatedM']/2;notch=np.array([ep[0]+n,ep[1]+n,ep[1]-n,ep[0]-n])
terrainObj=bpy.data.objects.get('1512 actual mapped land and river context');cutFaces=0;madeFaces=0;cutArea=0.
if terrainObj is not None:
 terrainObj.data=terrainObj.data.copy();bm=bmesh.new();bm.from_mesh(terrainObj.data);new=[]
 for face in list(bm.faces):
  vv=np.array([v.co for v in face.verts]);pp=np.stack([vv[:,0],-vv[:,1],vv[:,2]],1);min0=pp[:,:2].min(0);max0=pp[:,:2].max(0)
  if (max0<center-23).any()or(min0>center+23).any()or np.ptp(pp[:,2])>.15:continue
  pieces=[list(pp)];removedarea=False
  for bound in [court,notch]:
   out=[]
   for piece in pieces:
    exterior,inside=subtract(piece,bound)
    if len(inside)>=3:
     ar=abs(sum(cross2(inside[k][:2],inside[(k+1)%len(inside)][:2])for k in range(len(inside))))/2
     if ar>1e-6:removedarea=True;cutArea+=ar
    out.extend(exterior)
   pieces=out
  if not removedarea:continue
  idx=face.material_index;new.append((face,pieces,idx));cutFaces+=1
 for face,pieces,idx in new:
  bm.faces.remove(face)
  for ps in pieces:
   if len(ps)<3:continue
   for i in range(1,len(ps)-1):
    tri=np.array([ps[0],ps[i],ps[i+1]]);ar=abs(cross2(tri[1,:2]-tri[0,:2],tri[2,:2]-tri[0,:2])); 
    if ar<1e-7:continue
    verts=[bm.verts.new((v[0],-v[1],v[2]))for v in tri];f=bm.faces.new(verts);f.material_index=idx;madeFaces+=1
 bm.to_mesh(terrainObj.data);bm.free();terrainObj.data.update()
print('1577 candidate terrain cut',cutFaces,madeFaces,round(cutArea,2),flush=True)
# Physical Apple glass cylinder and court, approximate depth and stairs.
am=[];appleEmission=[]
for i,q in enumerate(ap['materials']):
 m=basic('1577 Apple '+q['name'],tuple(q['rgb']),q['roughness'],q['metallic']);N0=m.node_tree.nodes;L0=m.node_tree.links;B=N0.get('Principled BSDF')
 if i in [0,1]:
  # Thin architectural glass geometry: transparent transmitted light
  # + physical Fresnel reflection (avoid thick refraction in single shells).
  tr=N0.new('ShaderNodeBsdfTransparent');tr.inputs[0].default_value=(.98,.994,.997,1);gl=N0.new('ShaderNodeBsdfGlossy');gl.inputs['Color'].default_value=(*q['rgb'],1);gl.inputs['Roughness'].default_value=q['roughness'];fr=N0.new('ShaderNodeFresnel');fr.inputs['IOR'].default_value=q.get('ior',1.46);mix=N0.new('ShaderNodeMixShader');L0.new(fr.outputs[0],mix.inputs[0]);L0.new(tr.outputs[0],mix.inputs[1]);L0.new(gl.outputs[0],mix.inputs[2]);L0.new(mix.outputs[0],N0.get('Material Output').inputs['Surface'])
 elif q.get('transmission'):B.inputs['Transmission Weight'].default_value=q['transmission'];B.inputs['IOR'].default_value=q.get('ior',1.45)
 if q.get('emission'):B.inputs['Emission Color'].default_value=(*np.array(q['emission'])/max(q['emission']),1);B.inputs['Emission Strength'].default_value=max(q['emission']);appleEmission.append(B)
 am.append(m)
apple=mesh0('1577 actual dimension Apple glass pavilion candidate',aa['vertices'],aa['triangles'],aa['material_ids'],am)
# Actual mall mapped footprint, candidate 50m measured top cornice.
M=json.load(open(J/'superbrand-facades-1576/mall-facades-1576-public.json'));mmall=[];mallNight=[];mallDay=[];mallBs=[]
for z0 in M['faces']:
 a=np.array(z0['startXZ']);b=np.array(z0['endXZ']);len0=np.linalg.norm(b-a);hi=z0['topY']-z0['bottomY'];ma=basic('1577 Super Brand Mall facade %02d'%z0['edge'],(.31,.15,.12),.65);N=ma.node_tree.nodes;L=ma.node_tree.links;B=N.get('Principled BSDF');uv=N.new('ShaderNodeTexCoord');sep=N.new('ShaderNodeSeparateXYZ');L.new(uv.outputs['UV'],sep.inputs[0]);X=mathnode(N,L,'MULTIPLY',sep.outputs['X'],len0);Y0=mathnode(N,L,'MULTIPLY',sep.outputs['Y'],hi)
 def stripes(v,p,w):
  return mathnode(N,L,'LESS_THAN',mathnode(N,L,'FRACT',mathnode(N,L,'DIVIDE',v,p)),w)
 def mx(a,b,f):
  n=N.new('ShaderNodeMixRGB');L.new(f,n.inputs[0])
  for ix,x in [(1,a),(2,b)]:
   if isinstance(x,(tuple,list)):n.inputs[ix].default_value=tuple(x)+(1.,)if len(x)==3 else x
   else:L.new(x,n.inputs[ix])
  return n.outputs[0]
 # Red sandstone and cream linear belt courses / vertical recesses.
 row=stripes(Y0,1.9,.22);column=stripes(X,8.0,.32);sp=mx((.38,.16,.12),(.68,.49,.35),row);win=mathnode(N,L,'MULTIPLY',column,mathnode(N,L,'SUBTRACT',1.,row));sp=mx(sp,(.065,.086,.095),win);corn=mathnode(N,L,'GREATER_THAN',Y0,hi-8.2);gold=mx((.62,.36,.09),(.93,.73,.34),stripes(Y0,1.32,.24));color=mx(sp,gold,corn);L.new(color,B.inputs['Base Color']);mallBs.append((B,corn,N,L))
 ntex=N.new('ShaderNodeTexImage');ntex.image=bpy.data.images.load(str(J/'superbrand-facades-1576'/z0['nightTexture']));ntex.extension='CLIP';L.new(uv.outputs['UV'],ntex.inputs['Vector']);nm=N.new('ShaderNodeEmission');L.new(ntex.outputs['Color'],nm.inputs['Color']);nm.inputs['Strength'].default_value=.85;m0=N.new('ShaderNodeMixShader');L.new(B.outputs[0],m0.inputs[1]);L.new(nm.outputs[0],m0.inputs[2]);ns=mathnode(N,L,'MULTIPLY',ntex.outputs['Alpha'],0.);L.new(ns,m0.inputs[0]);mallNight.append(ns.node)
 dtex=N.new('ShaderNodeTexImage');dtex.image=bpy.data.images.load(str(J/'superbrand-facades-1576'/z0['dayTexture']));dtex.extension='CLIP';L.new(uv.outputs['UV'],dtex.inputs['Vector']);dm=N.new('ShaderNodeEmission');L.new(dtex.outputs['Color'],dm.inputs['Color']);dm.inputs['Strength'].default_value=.90;m1=N.new('ShaderNodeMixShader');L.new(m0.outputs[0],m1.inputs[1]);L.new(dm.outputs[0],m1.inputs[2]);ds=mathnode(N,L,'MULTIPLY',dtex.outputs['Alpha'],0.);L.new(ds,m1.inputs[0]);mallDay.append(ds.node);L.new(m1.outputs[0],N.get('Material Output').inputs['Surface']);mmall.append(ma)
 V0=np.array([[a[0],z0['bottomY'],a[1]],[b[0],z0['bottomY'],b[1]],[b[0],z0['topY'],b[1]],[a[0],z0['topY'],a[1]]]);me=bpy.data.meshes.new('1577 mall measured envelope face');me.from_pydata(np.stack([V0[:,0],-V0[:,2],V0[:,1]],1).tolist(),[],[(0,1,2,3)]);me.update();me.materials.append(ma);uv0=me.uv_layers.new(name='metric face UV');uv0.data.foreach_set('uv',[0,0,1,0,1,1,0,1]);o=bpy.data.objects.new('1577 Super Brand facade %02d'%z0['edge'],me);s.collection.objects.link(o)
po=np.array([q['startXZ']for q in M['faces']]);z0=M['faces'][0]['topY'];mesh=bpy.data.meshes.new('1577 mall mapped roof');vv=np.c_[po[:,0],np.full(len(po),z0),po[:,1]];mesh.from_pydata(np.stack([vv[:,0],-vv[:,2],vv[:,1]],1).tolist(),[],[tuple(range(len(po)))]);mesh.update();mesh.materials.append(basic('1577 roof concrete',(.34,.34,.32),.84));o=bpy.data.objects.new('1577 mall roof',mesh);s.collection.objects.link(o)
# Near-Pudong old material surfaces view-dependent photos became
# massive smeared blocks. Keep geometric envelopes, override photo
# material ONLY in candidate ring, not old Bund walking renderer.
oldOverride=[]
for o0 in bpy.data.objects:
 if o0.name in ('measured eastFacadeLandmarks','measured upperLandmarks','solid east context 281583582','solid east context 135635393'):
  m=basic('1577 physical glass proxy '+o0.name,(.22,.28,.31),.31,.48);N=m.node_tree.nodes;L=m.node_tree.links;B=N.get('Principled BSDF');g=N.new('ShaderNodeNewGeometry');sep=N.new('ShaderNodeSeparateXYZ');L.new(g.outputs['Position'],sep.inputs[0]);a=mathnode(N,L,'LESS_THAN',mathnode(N,L,'FRACT',mathnode(N,L,'DIVIDE',sep.outputs['Z'],4.10)),.15);mix=N.new('ShaderNodeMixRGB');L.new(a,mix.inputs[0]);mix.inputs[1].default_value=(.12,.21,.25,1);mix.inputs[2].default_value=(.42,.44,.42,1);L.new(mix.outputs[0],B.inputs['Base Color']);o0.data=o0.data.copy();o0.data.materials.clear();o0.data.materials.append(m);o0.data.polygons.foreach_set('material_index',np.zeros(len(o0.data.polygons),'i4'));oldOverride.append(o0.name)
print('1577 old removed',removed,'physical material overrides',oldOverride,'apple',len(aa['triangles']),'mall faces',len(M['faces']),flush=True)
# Hook into ring mode below; use illustrative additional street lights.
def mode1577(night):
 for m in mallNight:m.inputs[1].default_value=.9 if night else 0.
 for m in mallDay:m.inputs[1].default_value=0. if night else .9
 for B,corn,N,L in mallBs:
  B.inputs['Emission Color'].default_value=(.9,.58,.18,1)
  if night:
   if not B.inputs['Emission Strength'].is_linked:L.new(corn,B.inputs['Emission Strength'])
  else:
   for link in list(B.inputs['Emission Strength'].links):L.remove(link)
   B.inputs['Emission Strength'].default_value=0.
 for b0 in appleEmission:b0.inputs['Emission Strength'].default_value=2.5 if night else .3
 for l0 in lights:l0.data.energy=8500 if night else 0
