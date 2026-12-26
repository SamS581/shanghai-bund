"""Actual candidate: tested archival heritage facades plus lower terrace
patch at measured bin base, local corroborated foliage and source-informed
Kaishi dome/Bright tower context. All additions scoped to candidate.
No lower route claim; reject occluded patches or unqualified appearance."""
import bpy,bmesh,json,math,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_west_heritage_archival_1598.py').read_text();exec(compile(src.split('cases=')[0],'heritage_1598','exec'));J=p/'journey-expansion-1493';D=J/'signal-lower-landscape-1602';O=D/'actual-1606';O.mkdir(exist_ok=True)
# only observed lower-plane patches outside 8m legacy upper corridor
A=np.load(J/'signal-lower-terrace-1605/lower-terrace-mesh-private.npz');V=A['vertices'];F=A['triangles'];UV=A['uv'];G=np.load(J/'west-full-ground-direct-1570/direct-ground-profile-private.npz')
d=np.linalg.norm(V[:,None,[0,2]]-G['cameraPath'][None,:,:],axis=-1).min(1);keep=(d[F]>8.4).all(1);v=np.unique(F[keep]);idx=np.full(len(V),-1,'i4');idx[v]=np.arange(len(v));V=V[v];F=idx[F[keep]];UV=UV[v]
m=m0('1606 tested lower plaza source patch',(.37,.36,.35),.84);n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');u=n.new('ShaderNodeTexCoord');im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(J/'signal-lower-terrace-1605/lower-terrace-atlas-private.png'));im.extension='CLIP';l.new(u.outputs['UV'],im.inputs['Vector']);em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.95;l.new(em.outputs[0],n.get('Material Output').inputs[0])
me=bpy.data.meshes.new('1606 lower-terrace supported patches');me.from_pydata([tuple(world(q))for q in V],[],F.tolist());me.update();me.materials.append(m);uv=me.uv_layers.new(name='source-local-UV');uv.data.foreach_set('uv',UV[F].astype('f4').ravel());low=bpy.data.objects.new(me.name,me);s.collection.objects.link(low)
# Source-measured black rectangular bin; depth/doors are explicitly inferred.
a2=json.load(open(D/'lower-fixture-measurements-public.json'))['features'];left=np.array(a2['bin_top_left']['xyz']);right=np.array(a2['bin_top_right']['xyz']);base=np.array(a2['bin_base_left']['xyz']);c=(left+right)/2;vv=right-left;vv[1]=0;ww=np.linalg.norm(vv);u=vv/ww;v=np.array([-u[2],0,u[0]]);height=c[1]-base[1];c[1]=base[1]+height/2
dark=m0('1606 observed charcoal bin',(.035,.039,.038),.43,.25);rim=m0('1606 inferred lid seam',(.017,.02,.018),.55,.1);metal=m0('1606 observed muted metallic face',(.08,.09,.085),.48,.28)
def block(name,center,du,dv,dy,material):
 o0=np.array(center);a0=u*du*.5;b0=v*dv*.5;c0=np.array([0.,dy*.5,0.]);V0=[o0+i*a0+j*b0+k*c0 for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 return mesh(name,np.array(V0),[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],[material],[0]*6)
for offset in [-.25,.25]:
 q=c+u*ww*offset;block('1606 inferred twin bin body',q,ww*.48,.57,height-.06,dark);q0=q+[0,height/2-.011,0];block('1606 lid',q0,ww*.48,.61,.045,metal);block('1606 inferred recess',q+v*.294+[0,height*.23,0],ww*.40,.02,.10,rim)
# Densify only 0.4m corroborated foliage cells, use authored leaf geometry.
G=np.load(J/'west-full-static-fusion-1594/vegetation-anchors-private.npz');q=G['xyz'];rgb=G['rgb'];support=G['distinctReferenceCameras'];near=np.linalg.norm(q[:,[0,2]]-np.array([153,496]),axis=1)<55;q=q[near];rgb=rgb[near];support=support[near];rng=np.random.default_rng(1606);vv=[];ff=[];cc=[]
for xyz,col,nc in zip(q,rgb,support):
 for k in range(28+min(18,int(nc)*3)):
  center=xyz+rng.uniform(-.17,.17,3);theta=rng.uniform(0,2*np.pi);u0=np.array([math.cos(theta),rng.uniform(-.55,.55),math.sin(theta)]);u0/=np.linalg.norm(u0);v0=np.cross(u0,[0,1,0]);v0/=np.linalg.norm(v0);rad=rng.uniform(.035,.085);w=rng.uniform(.020,.056);i=len(vv);vv.extend([center-u0*rad,center+v0*w,center+u0*rad,center-v0*w,center+[0,rng.uniform(.005,.024),0]]);ff.extend([[i,i+1,i+4],[i+1,i+2,i+4],[i+2,i+3,i+4],[i+3,i,i+4]])
  # Source dusk RGB is a color guide; convert to scene-linear and
  # conservative albedo approximation, no invented opaque tree shell.
  c0=np.maximum(col,0.02)**2.2;c0=np.clip(c0*1.35+np.array([.012,.018,.006]),.018,.45);cc.extend([tuple(np.clip(c0*rng.uniform(.83,1.15),0,1))]*5)
mat=m0('1606 physical colored leaves',(.11,.18,.05),.7);b=mat.node_tree.nodes.get('Principled BSDF');attr=mat.node_tree.nodes.new('ShaderNodeVertexColor');attr.layer_name='source_leaf_color';mat.node_tree.links.new(attr.outputs[0],b.inputs['Base Color']);b.inputs['Subsurface Weight'].default_value=.05
me=bpy.data.meshes.new('1606 local leaf cluster geometry');me.from_pydata([tuple(world(q))for q in vv],[],ff);me.update();me.materials.append(mat);ca=me.color_attributes.new(name='source_leaf_color',type='FLOAT_COLOR',domain='POINT');ca.data.foreach_set('color',np.c_[np.asarray(cc,'f4'),np.ones(len(cc),'f4')].ravel());leaf=bpy.data.objects.new(me.name,me);s.collection.objects.link(leaf)
# Source-informed Kaishi and Bright candidates; exact mapped proxy names only.
D2=J/'west-signal-context-candidate';hide=[];ctx=[]
for key in ['kaishi','bright']:
 report=json.load(open(D2/f'{key}-geometry-v1-public.json'));way=report['way'];A=np.load(D2/f'{key}-geometry-v1-private.npz')
 for ob0 in bpy.data.objects:
  if ob0.name in [f'solid building {way}',f'solid east context {way}']:ob0.hide_render=True;hide.append(ob0.name)
 mats=[]
 for j,mt in enumerate(report['materials']):
  m=m0('1606 '+mt['name'],mt['rgb'],mt['roughness'],mt.get('metallic',0));N=m.node_tree.nodes;L=m.node_tree.links;b=N.get('Principled BSDF')
  if mt.get('observedAtlas'):
   P0=D2/mt['observedAtlas'];uv=N.new('ShaderNodeTexCoord');tx=N.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(P0));tx.extension='CLIP';L.new(uv.outputs['UV'],tx.inputs['Vector']);em=N.new('ShaderNodeEmission');L.new(tx.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.9;mx=N.new('ShaderNodeMixShader');L.new(tx.outputs['Alpha'],mx.inputs[0]);L.new(b.outputs[0],mx.inputs[1]);L.new(em.outputs[0],mx.inputs[2]);L.new(mx.outputs[0],N.get('Material Output').inputs[0])
  mats.append(m)
 V2=A['V'];F2=A['F'];M2=A['M'];U2=A['UV'];me=bpy.data.meshes.new('1606 '+key+' source-informed geometry');me.from_pydata([tuple(world(q))for q in V2],[],F2.tolist());me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',M2.astype('i4'));uv=me.uv_layers.new(name='source face UV');uv.data.foreach_set('uv',U2.astype('f4').ravel());ob0=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob0);ctx.append({'way':way,'triangles':len(F2)})
# Actual floor visibility audit; do not hide other terrain automatically.
for o0 in bpy.context.scene.objects:
 if o0.hide_render:
  try:o0.hide_set(True)
  except RuntimeError:pass
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();hits={}
for f0 in F[np.linspace(0,len(F)-1,min(36,len(F))).astype(int)]:
 q=V[f0].mean(0);hit,pt,nn,i0,obj,_=s.ray_cast(dg,world(q+[0,8,0]),Vector((0,0,-1)),distance=8.2);name=obj.name if hit else 'no-hit';hits[name]=hits.get(name,0)+1
rep={'lowerPatchTrianglesOutside8p4M':int(len(F)),'lowerPatchCameraRayHits':hits,'leafReferenceVoxelCount':len(q),'leafTriangles':len(ff),'binWidthMFromPicks':ww,'binHeightMFromPicks':height,'binDepthMInferred':.57,'oldExactProxiesHidden':hide,'context':ctx,'limits':'Source-supported local texture on flat candidate elevation; physical leaves authored within measured cells, no trunks inferred; bin depth/profile inferred; old generic surfaces may occlude patches. No walkability or real-world survey.'};rep['leafReferenceVoxelCount']=int(len(support));(O/'geometry-1606-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
cases={'signal-landscape-dusk':(200.,[153.,6.,500.]),'lower-plaza-dusk':(253.,[172.,-1.,516.]),'south-context-dusk':(242.,[160.,30.,625.])};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases);rows=[]
s.cycles.samples=12;s.cycles.adaptive_threshold=.07
for key in keys:
 sta,target=cases[key];po=pt(sta);C0=np.array([po[0],float(np.interp(sta,ST,YY))+1.65,po[1]]);fw=np.array(target)-C0;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23.;cam.data.clip_end=5000;s.render.filepath=str(O/(key+'.png'));t0=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'cameraWorldM':C0.tolist(),'actualRender':True,'seconds':time.time()-t0});(O/'report-1606-public.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
