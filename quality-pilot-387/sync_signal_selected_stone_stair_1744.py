"""Synchronize exact SELECTED dusk stair/terrain topology and bounded stone
material to another physical lighting mode, preserving all that mode's
pre-existing surface materials outside the local stone scope."""
import bpy,numpy as np,json,time,sys,hashlib
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-recessed-stair-render-1742';O=J/'signal-shared-stone-stair-1744';O.mkdir(exist_ok=True)
mode=sys.argv[sys.argv.index('--')+1] if '--'in sys.argv else 'day';assert mode in ('day','night')
s=bpy.context.scene;src=A/'signal-dusk-recessed-stair-candidate-1742.blend'
# Only call with a selected, actually validated source.
r=json.load(open(A/'stair-integration-public.json'));assert r['floorAudit']['candidateFloorHits']==r['floorAudit']['samples'] and len(r.get('actualViews',[]))>=4
exact=['1656 upper path scoped to fitted landward edge','1656 continuous graded mapped terrain','1742 source-constrained long recessed stair and guard']
with bpy.data.libraries.load(str(src),link=False)as (df,dt):
 assert all(n in df.objects for n in exact);dt.objects=list(exact)
imported=dt.objects;report={'mode':mode,'limits':'Same selected local stair and ground topology/visitor clearance, exact imported mesh geometry. Lighting and other surfaces unchanged, no navigation certification. Native stone group applied only within local source-supported scope.','meshes':[],'actualViews':[]}
def hashmesh(o):
 q=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',q);q=q.reshape(-1,3)
 T=np.asarray(o.matrix_world,float);q=q@T[:3,:3].T+T[:3,3];v=np.rint(q*1e5).astype('<i8')
 edges=np.empty(len(o.data.loops),dtype=np.int32);o.data.loops.foreach_get('vertex_index',edges)
 return hashlib.sha256(v.tobytes()+edges.astype('<i4').tobytes()).hexdigest()
for i,ob in enumerate(imported[:2]):
 target=bpy.data.objects[exact[i]];prior=list(target.data.materials);assert np.max(np.abs(np.array(target.matrix_world)-np.array(ob.matrix_world)))<1e-6
 sourceMaterials=list(ob.data.materials);assert len(sourceMaterials)==len(prior)
 sh=hashmesh(ob)
 if i==0:
  assert len(prior)==1
  gm=next(n.node_tree for n in sourceMaterials[0].node_tree.nodes if n.type=='GROUP'and n.node_tree.name.startswith('1737 local native granite'))
  mm=prior[0].copy();mm.name=f'1744 {mode} native local stone on previous upper material';nn=mm.node_tree.nodes;ll=mm.node_tree.links
  oo=next(n for n in nn if n.type=='OUTPUT_MATERIAL'and n.is_active_output);priorSocket=oo.inputs['Surface'].links[0].from_socket
  g=nn.new('ShaderNodeGroup');g.node_tree=gm;mix=nn.new('ShaderNodeMixShader');ll.new(g.outputs['Scope'],mix.inputs[0]);ll.new(priorSocket,mix.inputs[1]);ll.new(g.outputs['Surface'],mix.inputs[2]);ll.new(mix.outputs[0],oo.inputs['Surface']);prior=[mm]
 target.data=ob.data
 for j,m in enumerate(prior):target.data.materials[j]=m
 assert hashmesh(target)==sh
 report['meshes'].append({'name':target.name,'worldHash':sh,'triangles':len(target.data.polygons),'materialNames':[m.name if m else None for m in prior]})
 bpy.data.objects.remove(ob,do_unlink=True)
st=imported[2];s.collection.objects.link(st);report['meshes'].append({'name':st.name,'worldHash':hashmesh(st),'triangles':len(st.data.polygons)})
for name in r['geometry']['hiddenExactVisitorRootsInsideCavity']:
 x=bpy.data.objects.get(name)
 if x:x.hide_render=True
report['hiddenVisitorRoots']=r['geometry']['hiddenExactVisitorRootsInsideCavity']
# Actual test that terrain and upper stair meshes are visible and exact.
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-shared-{mode}-stone-stair-1744.blend'))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=32 if mode=='night' else 24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;cam=s.camera;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def render(label,C,T,W=900,H=650,F=600):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*F/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.filepath=str(O/(mode+'-'+label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);report['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[W,H]});(O/(mode+'-shared-stone-stair-public.json')).write_text(json.dumps(report,indent=2))
Dposes=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');Cs=Dposes['C'];fr=json.load(open(J/'signal-upper-paving-material-1735/owner-material-public-metadata.json'))['worldFrame'];o=np.array(fr['originXZ']);a=np.array(fr['alongSouthAxisXZ']);c=np.array(fr['crossRiverAxisXZ']);xx,zz=o+19*a-4.8*c
render('stair-source-pose69',Cs[69],[xx,-2.8,zz])
fit=json.load(open(J/'signal-recessed-stair-candidate-1739/stair-fit-public.json'));o=np.array(fit['originXZ']);a=np.array(fit['axisSouthXZ']);c=np.array(fit['axisRiverXZ']);s0,s4,t0,t1=fit['boundsVisualCandidate']
dg=bpy.context.evaluated_depsgraph_get()
for i,(st0,t)in enumerate([(s4-2,t0-1.6),(s0+3,t0-1.7)]):
 px,pz=o+st0*a+t*c;h,p,n,idx,obj,T=s.ray_cast(dg,w([px,4,pz]),Vector((0,0,-1)),distance=10);assert h and obj.name==exact[0]
 stt=st0-8 if st0>fit['q'][4]else st0+8;xx,zz=o+stt*a+(t+.8)*c;render(f'walk-bypass{i+1}',[px,float(p.z)+1.65,pz],[xx,float(p.z)+.1,zz],900,600,520)
