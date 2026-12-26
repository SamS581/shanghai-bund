"""Actual source-view screen of a short mapped deck extension and observed
bank-aligned rail. No new walkable route; preserve older geometry outside
exact local replacement span. Then optional measured-datum dock and boat
test in separate scene state; never force them onto incompatible water.
"""
import bpy,bmesh,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-outer-deck-corrected-1692';A=J/'signal-east-bank-railing-candidate';B=J/'signal-moored-vessel-candidate-1691';s=bpy.context.scene;cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def local(v):return np.array([float(v[0]),float(v[2]),-float(v[1])])
def mat(q,prefix):
 m=bpy.data.materials.new(prefix+' '+q['name']);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*q['rgb'],1);p.inputs['Roughness'].default_value=q.get('roughness',.8);p.inputs['Metallic'].default_value=q.get('metallic',0.)
 if 'emissionRgb' in q:p.inputs['Emission Color'].default_value=(*q['emissionRgb'],1);p.inputs['Emission Strength'].default_value=q.get('emissionStrengthDusk',q.get('emissionStrength',0))
 return m
def mesh_npz(path,name,mats):
 a=np.load(path);V,F=a['V'],a['F'];m=bpy.data.meshes.new(name);m.from_pydata([tuple(world(p))for p in V],[],F.tolist());m.update();o=bpy.data.objects.new(name,m);s.collection.objects.link(o)
 for q in mats:m.materials.append(q)
 m.polygons.foreach_set('material_index',a['M'].astype('i4'))
 if 'UV' in a and len(a['UV'].ravel())==len(m.loops)*2:uv=m.uv_layers.new(name='Surface UV');uv.data.foreach_set('uv',a['UV'].astype('f4').ravel())
 return o
r=json.load(open(A/'signal-east-bank-rail-public.json'));p=np.array(r['supportedRailPathXZ']);R0,R1=p[0],p[-1];d=(R1-R0)/np.linalg.norm(R1-R0);n=np.array(r['inwardNormalXZ']);length=np.linalg.norm(R1-R0)
# Scope original rail/curb replacement in world coordinates to exact small
# stretch between 1573 outer deck seam and mapped bank, not entire route.
old=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];me=old.data;report={'materialNames':[m.name for m in me.materials if m],'oldRailObject':old.name,'oldRailOriginalFaces':len(me.polygons),'pathXZ':p.tolist(),'lengthM':float(length)}
# Identify target materials by actual material name and above-deck placement.
# Existing railing and cap faces in the rectangular 7.77m segment are clipped;
# other walls/support surfaces and all objects outside this span remain.
bm=bmesh.new();bm.from_mesh(me)
for origin,normal in [(R0,d),(R1,-d),(R0-.32*n,n),(R0+5.8*n,-n)]:
 pp=world([origin[0],0.,origin[1]]);nn=Vector((float(normal[0]),-float(normal[1]),0.));inv=old.matrix_world.inverted();co=inv@pp;normalLocal=old.matrix_world.to_3x3().transposed()@nn
 bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.00005,plane_co=co,plane_no=normalLocal,clear_inner=False,clear_outer=False)
drop=[];counts={};materialNames=[m.name if m else ''for m in me.materials]
for face in bm.faces:
 q=local(old.matrix_world@face.calc_center_median());xz=q[[0,2]];t=(xz-R0)@d;lat=(xz-R0)@n;mn=materialNames[face.material_index].lower()
 # Do not remove foundations below old deck. The combined mesh is the
 # exact previous rail/curb and retaining edge, not generic terrain.
 if 0.0001<t<length-.0001 and -.3199<lat<5.7999 and q[1]>-3.10 and face.material_index in (1,2):
  drop.append(face);counts[mn]=counts.get(mn,0)+1
bmesh.ops.delete(bm,geom=drop,context='FACES_ONLY');report['scopedOldRailFacesRemoved']=len(drop);report['removedByMaterial']=counts;bm.to_mesh(me);bm.free();me.update();report['oldRailNewFaces']=len(me.polygons)
# Physical new deck. Use metric stone slab material maps from earlier
# source-guided PBR fallback. For this inferred extension no texture baked
# from a single photo or unsupported source appearance.
deckMat=mat({'name':'local pale gray dry granite slabs','rgb':[.43,.44,.43],'roughness':.86},'1690');n0=deckMat.node_tree.nodes;l0=deckMat.node_tree.links;bs=n0.get('Principled BSDF');uv=n0.new('ShaderNodeUVMap');uv.uv_map='Surface UV';D=J/'signal-plaza-paving-bands-candidate'
for fn,cs,slot in [('plaza-slabs-basecolor.png','sRGB','Base Color'),('plaza-slabs-roughness.png','Non-Color','Roughness')]:
 e=n0.new('ShaderNodeTexImage');e.image=bpy.data.images.load(str(D/fn),check_existing=True);e.image.colorspace_settings.name=cs;e.extension='REPEAT';l0.new(uv.outputs[0],e.inputs[0]);l0.new(e.outputs['Color'],bs.inputs[slot])
e=n0.new('ShaderNodeTexImage');e.image=bpy.data.images.load(str(D/'plaza-slabs-height.png'),check_existing=True);e.image.colorspace_settings.name='Non-Color';e.extension='REPEAT';l0.new(uv.outputs[0],e.inputs[0]);b=n0.new('ShaderNodeBump');b.inputs['Strength'].default_value=.55;b.inputs['Distance'].default_value=.012;l0.new(e.outputs['Color'],b.inputs['Height']);l0.new(b.outputs[0],bs.inputs['Normal'])
wall=mat({'name':'inferred gray river retaining stone','rgb':[.31,.32,.30],'roughness':.88},'1690')
deck=mesh_npz(J/'signal-outer-deck-1690/outer-deck-visual-candidate-private.npz','1690 limited mapped outer deck extension',[deckMat,wall]);rm=[mat(q,'1690')for q in r['materials']]
rail=mesh_npz(A/'signal-east-bank-rail-7m-unselected.npz','1690 source-fit east bank rail 7.77m',rm)
curb=mesh_npz(A/'signal-east-bank-curb-7m-unselected.npz','1690 inferred shallow stone curb 7.77m',rm)
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
# Ground support below rail points, actual physical geometry raycast.
hits=[]
for t in np.linspace(.05,.95,10):
 XZ=R0+t*(R1-R0);origin=world([XZ[0],r['curbFootY']+.04,XZ[1]]);hit,co,norm,idx,obj,_=s.ray_cast(dg,origin,Vector((0,0,-1)),distance=4)
 hits.append({'t':float(t),'hit':obj.name if hit else None,'Y':float(co.z)if hit else None})
report['railBaseDownRays']=hits;report['deckTriangles']=len(deck.data.polygons);report['railTriangles']=len(rail.data.polygons);report['curbTriangles']=len(curb.data.polygons);report['limits']='Short source-aligned rail/curb, mapped bank deck extension and inferred grade. Actual lamp remains unselected outside support. No navigation expansion; safety/grade not surveyed. Old rail cut only bounded local above-deck portion.'
# Save physical candidate before any offscreen rendering memory modifications.
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-rail-deck-1690.blend'));(O/'rail-deck-render-public.json').write_text(json.dumps(report,indent=2))
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array(cfg['targetXYZ'])-c0
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';hidden=[]
for ob in s.objects:
 if ob.type=='MESH' and not ob.hide_render and ob.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):
  ob.hide_render=True;hidden.append(ob)
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=8;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
report['actualPreviewViews']=[]
for label,c in [('source65',C[65]),('source64',C[64]),('walk',c0)]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/f'{label}-rail-deck-preview.png');st=time.time();bpy.ops.render.render(write_still=True);report['actualPreviewViews'].append({'view':label,'seconds':time.time()-st});(O/'rail-deck-render-public.json').write_text(json.dumps(report,indent=2))
