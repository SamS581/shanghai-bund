"""Create actual mature canopy geometry from stereo-bounded multiview
foliage hull. Preserve plaza saplings; infer leaf clusters, branch support
and source-informed dusk color separately from measured stereo locations."""
import bpy,bmesh,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-left-canopy-1683';s=bpy.context.scene;rng=np.random.default_rng(1683)
d=np.load(O/'left-canopy-private.npz');V0=d['V'];rgb=d['RGB'];dist=d['measurementDistanceM'];report=json.load(open(O/'left-canopy-public.json'))
sel=(dist<=1.25)&(d['support']>=5);V0=V0[sel];rgb=rgb[sel];dist=dist[sel];report['selectedVoxelCount']=int(len(V0));report['selectedMaxStereoDistanceM']=1.25
def world(v):return np.array([v[0],-v[2],v[1]],dtype=float)
def lin(x):x=np.clip(np.asarray(x)/255,0,1);return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
# Quantile palette of observed source and stereo color, with slight physical
# reflectance adjustment; materials are opaque and shaded, not photo cards.
g=rgb.mean(1);cuts=np.percentile(g,np.arange(0,105,5));mats=[]
for i in range(20):
 sel=(g>=cuts[i])&(g<=cuts[i+1]);c=lin(np.median(rgb[sel],0));c=np.clip(c*1.7,.012,.16)
 mat=bpy.data.materials.new(f'1683 measured-color mature foliage {i:02d}');mat.use_nodes=True;b=mat.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=.84;b.inputs['Emission Color'].default_value=(*(c*.45),1);b.inputs['Emission Strength'].default_value=.17
 mats.append(mat)
# Low-profile internal foliage cores on stereo-constrained voxels plus
# thousands of individually oriented irregular small leaf polygons.
bm=bmesh.new();bmesh.ops.create_icosphere(bm,subdivisions=1,radius=1);bm.verts.ensure_lookup_table();bm.verts.index_update();I=np.array([v.co[:]for v in bm.verts]);IF=np.array([[v.index for v in f.verts]for f in bm.faces]);bm.free()
verts=[];faces=[];mi=[];rng=np.random.default_rng(1683)
def add(v,f,m):
 i=len(verts);verts.extend(v);faces.extend([[i+k for k in q]for q in f]);mi.extend([m]*len(f))
for k,(v,c)in enumerate(zip(V0,rgb)):
 x=world(v);base=int(np.clip(np.searchsorted(cuts,c.mean(),side='right')-1,0,19))
 if rng.random()<.46:
  z=rng.uniform(-.10,.10,3)+x;sz=rng.uniform(.17,.30,3);add(I*sz+z,IF,max(0,base-3))
 # leaf scale ~8–16 cm, clusters randomized within actual 0.7 m cell.
 # A folded quadrilateral approximates curvature; no billboard camera-facing.
 for j in range(8):
  q=x+rng.uniform(-.31,.31,3);normal=rng.normal(size=3);normal/=np.linalg.norm(normal);a=np.cross(normal,[0,0,1]);a/=max(np.linalg.norm(a),1e-6);b=np.cross(normal,a);b/=max(np.linalg.norm(b),1e-6)
  L=rng.uniform(.078,.18);W=L*rng.uniform(.48,.85);bend=rng.uniform(.008,.034)
  poly=[q-a*L,q-b*W,q+a*L,q+b*W,q+normal*bend];add(poly,[(0,1,4),(1,2,4),(2,3,4),(3,0,4)],int(np.clip(base+rng.integers(-3,4),0,19)))
me=bpy.data.meshes.new('1683 physically modeled stereo-bounded mature tree leaves');me.from_pydata(verts,[],faces);me.update()
for m in mats:me.materials.append(m)
me.polygons.foreach_set('material_index',np.array(mi,dtype='i4'));ob=bpy.data.objects.new('1683 observed mature roadside canopy hull foliage',me);s.collection.objects.link(ob)
# Separately infer approximate supporting trunks in dense canopy clusters.
# Use 2D density peaks of measured visual hull to avoid trunks on roads.
from collections import Counter
bins=Counter((round(float(x)/3)*3,round(float(z)/3)*3)for x,y,z in V0 if y>3.0)
candidates=[]
for (x,z),cnt in bins.most_common():
 if cnt<25 or any(np.linalg.norm(np.array([x,z])-a[:2])<5.5 for a in candidates):continue
 candidates.append((x,z,cnt))
 if len(candidates)>=8:break
mat=bpy.data.materials.new('1683 approximate mature roadside tree bark');mat.use_nodes=True;b=mat.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(.048,.035,.023,1);b.inputs['Roughness'].default_value=.9
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();roots=[]
def cylinder(name,a,b,r0,r1):
 a,b=Vector(a),Vector(b);delta=b-a;seg=7;zz=delta.length;d=delta.normalized();i=d.cross(Vector((0,0,1)))
 if i.length<.01:i=Vector((1,0,0))
 i.normalize();j=d.cross(i);vs=[tuple(pt+rad*(math.cos(t)*i+math.sin(t)*j))for pt,rad in [(a,r0),(b,r1)]for t in np.arange(seg)*2*np.pi/seg];fs=[(k,(k+1)%seg,(k+1)%seg+seg,k+seg)for k in range(seg)]
 mm=bpy.data.meshes.new(name);mm.from_pydata(vs,[],fs);mm.materials.append(mat);o=bpy.data.objects.new(name,mm);s.collection.objects.link(o);return o
import math
trunks=[]
for x,z,cnt in candidates:
 # Ground query starts below foliage and accepts only terrain/footway
 # or plaza land, rejecting road asphalt and mapped buildings.
 hit,loc,no,idx,obj,matrix=s.ray_cast(dg,Vector((x,-z,1.)),Vector((0,0,-1)),distance=15)
 if not hit or not obj or loc.z>-2 or loc.z<-7.5:continue
 mn=obj.data.materials[obj.data.polygons[idx].material_index].name if idx>=0 and idx<len(obj.data.polygons) and len(obj.data.materials) else ''
 if 'carriageway' in mn or 'water' in mn or 'city proxy' in obj.name or 'building' in obj.name:continue
 p=V0[np.linalg.norm(V0[:,[0,2]]-[x,z],axis=1)<4.5]
 if len(p)<15:continue
 top=np.percentile(p[:,1],30);a=np.array([x,-z,loc.z+.02]);t=np.array([x,-z,top+.3])
 trunks.append(cylinder(f'1683 inferred tree trunk {len(roots)}',a,t,.26,.10));roots.append({'groundXYZ':list(a),'topZ':float(t[2]),'groundMaterial':mn})
 for k in range(3):
  xy=rng.uniform(-2.4,2.4,2);tip=t+[xy[0],xy[1],rng.uniform(.8,2.4)];trunks.append(cylinder('1683 inferred branch',t-[0,0,1.5],tip,.09,.026))
report.update({'foliageTriangles':len(faces),'modeledLeafCount':int(len(V0)*8),'inferredGroundedTrunks':len(roots),'trunkGroundContacts':roots,'renderLimits':'Physical foliage cells constrained to source support and stereo; exact branches and individual trees not measured. No new accessible geometry.'});(O/'mature-canopy-render-public.json').write_text(json.dumps(report,indent=2))
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array([-25.,-2.,5.]);cam=s.camera
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=6;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
rows=[]
for lab,c,enable in [('source65-preview',C[65],True),('source70-preview',C[70],True),('walk-preview',c0,True)]:
 for obj in [ob]+trunks:obj.hide_render=not enable
 cam.location=Vector(world(c));cam.rotation_euler=(Vector(world(c+delta))-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(lab+'.png'));st=time.time();bpy.ops.render.render(write_still=True);rows.append({'view':lab,'seconds':time.time()-st})
 report['views']=rows;(O/'mature-canopy-render-public.json').write_text(json.dumps(report,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-left-canopy-1683.blend'))
