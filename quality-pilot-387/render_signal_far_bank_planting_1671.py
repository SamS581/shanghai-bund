"""Physical distant-tree band, constrained by mapped bank and multi-camera
source-color support. Individual trees are inferred scenery. Keep all
west-shore geometry unchanged. Never include source images in the output."""
import bpy,bmesh,numpy as np,json,time,sys,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-far-bank-planting-1671';O.mkdir(exist_ok=True)
s=bpy.context.scene;rng=np.random.default_rng(1671)
q=json.load(open(O/'far-bank-crowns-private.json'));rr=json.load(open(O/'far-bank-planting-public.json'))
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
def lin(c):
 c=np.asarray(c)/255.;return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
mats=[]
# Clustered source-median colors in bounded luminance. No image projections.
for i in range(12):
 f=.58+1.06*i/11
 color=np.array([.028,.059,.025])*f
 m=bpy.data.materials.new('1671 inferred foliage %02d'%i);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=.92
 b.inputs['Emission Color'].default_value=(*(color*.65),1);b.inputs['Emission Strength'].default_value=.20
 mats.append(m)
trunk=bpy.data.materials.new('1671 distant tree bark');trunk.use_nodes=True;trunk.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.055,.037,.024,1);mats.append(trunk)
bm=bmesh.new();bmesh.ops.create_icosphere(bm,subdivisions=2,radius=1.);bm.verts.ensure_lookup_table();bm.verts.index_update()
I=np.array([v.co[:] for v in bm.verts]);IF=np.array([[v.index for v in f.verts]for f in bm.faces]);bm.free()
V=[];F=[];M=[];accepted=[];rejected=[]
def append_ico(c,sz,mi):
 a=rng.uniform(-np.pi,np.pi);rot=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
 j=len(V);V.extend((I*sz@rot.T+c).tolist());F.extend((IF+j).tolist());M.extend([mi]*len(IF))
def append_trunk(c,height,diam=.20):
 j=len(V);ns=6;rad=diam/2
 V.extend([(c[0]+rad*np.cos(t),c[1]+rad*np.sin(t),c[2]+h)for h in(0,height)for t in np.arange(ns)*2*np.pi/ns])
 for i in range(ns):F.extend([[j+i,j+(i+1)%ns,j+ns+(i+1)%ns],[j+i,j+ns+(i+1)%ns,j+ns+i]]);M.extend([12,12])
for t in q:
 a=np.array(t['positionBlender'],dtype=float);h=float(t['heightM'])
 hit,loc,no,ix,ob,matrix=s.ray_cast(deps,Vector((a[0],a[1],25.)),Vector((0,0,-1)),distance=40)
 if not hit or loc.z>-1.7 or loc.z<-4.5:
    rejected.append({'station':t['bankStationM'],'firstSurface':ob.name if hit else 'none','surfaceZ':float(loc.z)if hit else None});continue
 a[2]=loc.z+.03
 # Broad leafy silhouette built from nonuniform overlapping crown lobes.
 # Crest roughly at inferred height, scale/position random but bounded.
 width=h*rng.uniform(.70,1.02);base=a+[0,0,h*.56];c0=base+[0,0,h*.12]
 # Dark cores, several smaller irregular crown clusters, tall center.
 append_ico(c0,np.array([width*.38,width*.38,h*.30]),int(rng.integers(1,6)))
 for j in range(11):
    ang=rng.uniform(0,2*np.pi);rad=rng.uniform(.10,.36)*width
    c=base+[rad*np.cos(ang),rad*np.sin(ang),h*rng.uniform(.04,.30)]
    scale=np.array([width*rng.uniform(.19,.32),width*rng.uniform(.18,.31),h*rng.uniform(.18,.28)])
    append_ico(c,scale,int(rng.integers(2,12)))
 append_trunk(a,h*.51,diam=.20+.025*h);accepted.append(t['bankStationM'])
me=bpy.data.meshes.new('1671 source-constrained estimated far-bank canopy');me.from_pydata(V,[],F);me.update()
for m in mats:me.materials.append(m)
me.polygons.foreach_set('material_index',np.array(M,dtype='i4'));me.polygons.foreach_set('use_smooth',np.array([a!=12 for a in M],dtype='?'))
ob=bpy.data.objects.new('1671 physically rendered scenic far-bank trees',me);s.collection.objects.link(ob)
rr.update({'actualGroundedCrownCount':len(accepted),'excludedBySceneGroundRay':len(rejected),'canopyTriangles':len(F),'groundRejectedSample':rejected[:8]})
(O/'far-bank-planting-render-public.json').write_text(json.dumps(rr,indent=2))
d=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=d['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array(cfg['targetXYZ'])-c0
cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.13;s.render.use_persistent_data=True
rows=[]
for label,c in [('source65',C[65]),('source62',C[62]),('walk-eye',c0),('walk-translated',c0+[-.45,0,-4.])]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(label+'-planting-dusk.png'));st=time.time();bpy.ops.render.render(write_still=True);rows.append({'view':label,'seconds':time.time()-st})
 rr['views']=rows;(O/'far-bank-planting-render-public.json').write_text(json.dumps(rr,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-far-bank-planting-1671.blend'))
