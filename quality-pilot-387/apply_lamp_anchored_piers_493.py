"""Candidate: replace unsupported periodic tiny piers with matching stone
supports anchored beneath existing triangulated lamps; retain prior measured
piers. The measured local pier uses triangulated corners and a separate true
photo face. Repair a 5.52 m local rail crest whose source alignment was
validated independently. Repeated dimensions elsewhere are estimates."""
import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text()
exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
exec(compile((p/'mode_physical_switch_483.py').read_text(),'optional_physical_mode','exec'))
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
d=p/'rail-crops-490';fit=json.load(open(d/'pier-fit-private.json'));curve=json.load(open(d/'curve-fit-private.json'))
def world(o):return np.array([o.matrix_world@v.co for v in o.data.vertices])
cap=bpy.data.objects['solid continuous rail cap'];a=world(cap);z=-a[:,1];zgrid=np.arange(z.min(),z.max()+.01,.1);xs=[];zs=[];ys=[]
for z0 in zgrid:
 sel=np.abs(z-z0)<.12
 if not sel.any():continue
 v=a[sel];top=v[v[:,2]>v[:,2].max()-.012];zs.append(z0);ys.append(top[:,2].mean());xs.append(top[:,0].mean())
zs,xs,ys=map(np.array,(zs,xs,ys))
P=np.array(curve['curveWorldM']);zlo,zhi=P[0,2],P[-1,2]
def topX(z):return np.interp(z,zs,xs)
def local_delta(z):
 x0=topX(z);x1=np.interp(z,P[:,2],P[:,0]);w=np.minimum(np.clip((z-zlo+1.0)/1.0,0,1),np.clip((zhi+1.0-z)/1.0,0,1));w=w*w*(3-2*w)
 return (x1-x0)*w,(P[0,1]-np.interp(z,zs,ys))*w
warped=[]
for o in bpy.data.objects:
 if o.type!='MESH':continue
 near=o.name.startswith(('solid continuous rail cap','steel tension wire','leaning steel post','continuous photo-guided stone river rail curb','continuous physical seawall'))
 pav=o.name.startswith('photographic paving band')
 if not (near or pav):continue
 coords=world(o);z=-coords[:,1];sel=(z>zlo-1)&(z<zhi+1)
 if not sel.any():continue
 base=coords.copy();dx,dy=local_delta(z[sel]);ref=topX(z[sel])
 if pav:
  w=np.clip((coords[sel,0]-(ref-2.2))/2.2,0,1);w=w*w*(3-2*w);coords[sel,0]+=dx*w
 elif o.name.startswith(('continuous photo-guided stone river rail curb','continuous physical seawall')):
  coords[sel,0]+=dx
 else:
  coords[sel,0]+=dx
  ground=np.array([gy(x,z0) for x,z0 in zip(ref,z[sel])]);w=np.clip((coords[sel,2]-ground-.22)/np.maximum(np.interp(z[sel],zs,ys)-ground-.22,.2),0,1);coords[sel,2]+=dy*w
 if not np.any(np.abs(coords-base)>1.e-6):continue
 if o.data.users>1:o.data=o.data.copy()
 inv=o.matrix_world.inverted()
 for i in np.flatnonzero(sel):o.data.vertices[int(i)].co=inv@Vector(coords[i])
 o.data.update();warped.append(o.name)
old=[o for o in bpy.data.objects if o.name.startswith(('inferred granite pier','inferred pier cap'))]
for o in old:o.hide_render=True;o.hide_viewport=True
measured=[o for o in bpy.data.objects if o.name.startswith('measured granite pier')]
def center(o):
 a=world(o);return a.mean(0)
measz=[-center(o)[1] for o in measured]
lamps=sorted([o for o in bpy.data.objects if o.name.startswith('lamp pole')],key=lambda o:-center(o)[1])
# Native face material uses the observed consensus, attenuated dark capture
# illumination; elsewhere the prior measured granite photograph is reused.
oldma=bpy.data.materials['rail actual granite surface']
ma=bpy.data.materials.new('493 observed pier stone face');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links
bs=n.get('Principled BSDF');bs.inputs['Roughness'].default_value=.73
u=n.new('ShaderNodeUVMap');u.uv_map='PierUV';t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(d/'pier-front-consensus.png'));t.image.pack();l.new(u.outputs[0],t.inputs['Vector']);sc=n.new('ShaderNodeVectorMath');sc.operation='SCALE';sc.inputs['Scale'].default_value=1.45;l.new(t.outputs['Color'],sc.inputs[0]);l.new(sc.outputs[0],bs.inputs['Base Color'])
repma=oldma.copy();repma.name='493 repeated observed granite style';nn=repma.node_tree.nodes
for x in nn:
 if x.type=='UVMAP':x.uv_map='PierUV'
side=bpy.data.materials['stone structure'];added=[];reports=[]
def mesh_box(name,front,back,frontma,sidema,bevel=.008):
 # front/back order top-left, top-right, bottom-right, bottom-left.
 vs=[(q[0],-q[2],q[1]) for q in list(front)+list(back)]
 fs=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(3,7,6,2),(0,4,7,3),(1,2,6,5)]
 me=bpy.data.meshes.new(name);me.from_pydata(vs,[],fs);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);me.materials.append(frontma);me.materials.append(sidema)
 uv=me.uv_layers.new(name='PierUV')
 for po in me.polygons:
  po.material_index=0 if po.index==0 else 1
  for k,li in enumerate(po.loop_indices):uv.data[li].uv=[(0,1),(0,0),(1,0),(1,1)][k]
 if bevel:
  b=o.modifiers.new('small stone edge wear','BEVEL');b.width=bevel;b.segments=2
  w=o.modifiers.new('planar normals','WEIGHTED_NORMAL')
 added.append(o);return o
fitpts=np.array(fit['cornersWorldM']);localz=fit['pier']['frontCenterXZ'][1]
for lamp in lamps:
 v=center(lamp);lz=-float(v[1]);lx=float(v[0])
 if min([abs(lz-z0) for z0 in measz] or [999])<1.5:continue
 islocal=abs(lz-localz)<1.8
 if islocal:
  tl,tr,bl,br=fitpts[:4];front=np.array([tl,tr,br,bl]);tangent=np.array(fit['pier']['tangentXZ']);outward=np.array(fit['pier']['outwardXZ']);depth=float(fit['pier']['depthM'])
  for k in (2,3):front[k,1]=gy(front[k,0],front[k,2])-.025
  fma=ma
 else:
  dz=.8;tx=float(topX(lz+dz)-topX(lz-dz))/(2*dz);tangent=np.array([tx,1.]);tangent/=np.linalg.norm(tangent);outward=np.array([tangent[1],-tangent[0]])
  width=1.50;depth=.39;topXZ=np.array([lx,lz])-outward*.19;ground=gy(*topXZ);top=float(np.interp(lz,zs,ys))+.11;bottom=ground-.025
  front=np.array([[*(topXZ-tangent*width/2)[:1],top,(topXZ-tangent*width/2)[1]],[*(topXZ+tangent*width/2)[:1],top,(topXZ+tangent*width/2)[1]],[*(topXZ+tangent*width/2-outward*.12)[:1],bottom,(topXZ+tangent*width/2-outward*.12)[1]],[*(topXZ-tangent*width/2-outward*.12)[:1],bottom,(topXZ-tangent*width/2-outward*.12)[1]]])
  fma=repma
 back=front.copy();back[:,[0,2]]+=outward*depth
 # Thin oversailing cap on every actual lamp support, consistent with observed design.
 capfront=front.copy();capback=back.copy();capfront[:2,1]+=.045;capfront[2:]=capfront[[1,0]];capfront[2:,1]-=.065;capback[:2,1]+=.045;capback[2:]=capback[[1,0]];capback[2:,1]-=.065
 capfront[:,[0,2]]-=outward*.025;capback[:,[0,2]]+=outward*.025
 o=mesh_box('493 '+('measured' if islocal else 'lamp anchored inferred')+' pier '+lamp.name,front,back,fma,side)
 mesh_box('493 stone cap '+lamp.name,capfront,capback,side,side,.006)
 o['sourceStatus']='independently triangulated front / approximate unseen side' if islocal else 'measured lamp anchor; repeated observed style dimensions estimated'
 reports.append({'measured':islocal,'lampAnchor':lamp.name,'height':float(front[:2,1].mean()-front[2:,1].mean()),'width':float(np.linalg.norm(front[1]-front[0])),'depth':depth})
rep={'inferredOldHidden':len(old),'retainedMeasured':len(measured),'newSupports':len(reports),'directlyMeasuredNew':sum(x['measured'] for x in reports),'localRailSupportedM':curve['supportedMeters'],'localRailChangedMeshes':len(warped),'supportSizes':reports,'limits':'Measured lamp centers and one triangulated pier; repeated styles inferred, not individually surveyed. Local rail warp is blended into unchanged geometry; no unsupported new poles.'}
(p/'lamp-pier-493-scene-report.json').write_text(json.dumps(rep,indent=2))
bpy.context.scene.render.use_persistent_data=False
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-493-lamp-piers-candidate.blend'))
print(rep,flush=True)
