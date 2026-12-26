"""Correct all authored closed component normals, then test actual static
landing source colors on the upper physical face only. Source65 not fit.
"""
import bpy,bmesh,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-stair-coherent-1703';O=J/'signal-stair-landing-color-1704';s=bpy.context.scene;cam=s.camera
d=json.load(open(A/'stair-fit-1703-public.json'));g=d['connectedGuardFit'];t=d['topWarningStripe'];P=np.array(t['farObservedXYZ']);Q=np.array(t['nearObservedXYZ']);axis=np.array(g['axis']);side=(Q-P)/np.linalg.norm(Q-P);side[1]=0;side/=np.linalg.norm(side);width=np.linalg.norm(Q-P);length=g['commonEndM'];y=t['Y']
ob=bpy.data.objects['1703 source-bounded stair and connected landing'];me=ob.data
def local(v):return np.array([float(v[0]),float(v[2]),-float(v[1])])
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def coords(v):return np.linalg.pinv(np.stack([axis,side],axis=1))@(v-P)
# The explicit quad generator can produce inward closed normals depending on
# local axis orientation. Recalculate outward per closed component first.
pre=sum(1 for p in me.polygons if p.material_index==0 and p.normal.z<-.6)
bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(me);bm.free();me.update()
post=sum(1 for p in me.polygons if p.material_index==0 and p.normal.z<-.6)
uv=me.uv_layers.get('LandingUV')or me.uv_layers.new(name='LandingUV')
arr=np.zeros((len(me.loops),2),dtype=np.float32);top=[]
pinv=np.linalg.pinv(np.stack([axis,side],axis=1))
for p in me.polygons:
 v=local(ob.matrix_world@p.center);tb=pinv@(v-P)
 if p.material_index==0 and p.normal.z>.6 and abs(v[1]-y)<.035 and -.01<tb[0]<length+.01:top.append(p.index)
 for i in p.loop_indices:
  a=local(ob.matrix_world@me.vertices[me.loops[i].vertex_index].co);q=pinv@(a-P);arr[i]=(q[0]/length,1-q[1]/width)
uv.data.foreach_set('uv',arr.ravel())
base=me.materials[0];new=base.copy();new.name='1704 source-supported landing pavement';new.use_nodes=True;N=new.node_tree.nodes;L=new.node_tree.links;o=next(k for k in N if k.bl_idname=='ShaderNodeOutputMaterial'and k.is_active_output);prev=o.inputs['Surface'].links[0].from_socket;L.remove(o.inputs['Surface'].links[0])
u=N.new('ShaderNodeUVMap');u.uv_map='LandingUV';pic=N.new('ShaderNodeTexImage');pic.image=bpy.data.images.load(str(O/'landing-source-color-private.png'));pic.extension='CLIP';pic.image.alpha_mode='STRAIGHT';L.new(u.outputs[0],pic.inputs[0]);em=N.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1;L.new(pic.outputs['Color'],em.inputs['Color']);mix=N.new('ShaderNodeMixShader');L.new(pic.outputs['Alpha'],mix.inputs[0]);L.new(prev,mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],o.inputs['Surface']);new.cycles.emission_sampling='NONE'
me.materials.append(new);idx=len(me.materials)-1
rep={'downwardPavingFacesBefore':pre,'downwardPavingFacesAfter':post,'selectedUpperFaces':len(top),'textureAreaM2':float(sum(me.polygons[i].area for i in top)),'limits':'Actual-source texture on provisional plane only. All closed authored components normal corrected. No change to actual road, walkway navigation, or geometry beyond previous candidate.'}
assert len(top)>0 and post==0
def apply(v):
 for i in top:me.polygons[i].material_index=idx if v else 0
apply(True);bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-stair-textured-1704.blend'))
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);fw=np.array(cfg['targetXYZ'])-c0
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
for o in s.objects:
 if o.type=='MESH' and not o.hide_render and o.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):o.hide_render=True
s.render.resolution_x=900;s.render.resolution_y=900;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0.
rep['views']=[]
for name,c in [('source65',C[65]),('source68',C[68]),('walk',c0)]:
 cam.location=world(c);cam.rotation_euler=(world(c+fw)-cam.location).to_track_quat('-Z','Y').to_euler()
 for en in (False,True):
  apply(en);label=name+('-textured'if en else '-corrected')+'-preview';s.render.filepath=str(O/(label+'.png'));st=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'view':name,'variant':'textured'if en else 'corrected','seconds':time.time()-st});(O/'landing-render-public.json').write_text(json.dumps(rep,indent=2))
