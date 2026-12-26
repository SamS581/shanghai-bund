"""Actual shared-scene physical ring candidate: mapped asphalt and
previous verified road paint, reconstructed central landscape geometry,
IFC twin mapped glass envelopes with 2026 trained light-band positions
and support-gated real night radiance. Approximate geometry/materials;
no source photograph projected over whole scene."""
import bpy,bmesh,math,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_pearl_ring_refined_1551.py').read_text();exec(compile(src.split('# Candidate gallery optical aperture')[0],'refined_ring_base','exec'));j=p/'journey-expansion-1493';D=j/'ring-island-physical-1566';O=D/'actual-1577';O.mkdir(exist_ok=True);s=bpy.context.scene
# Source-constrained authored red flowers and gold arched light ornaments.
A=np.load(D/'island-physical-1566-mesh.npz');vv=A['V'];ff=A['F'];mi=A['M'];pal=[(.16,.025,.035),(.40,.020,.035),(.09,.18,.045),(.72,.39,.045),(.66,.23,.018),(.055,.54,.15),(.42,.021,.035)]
imats=[]
for i,c in enumerate(pal):
 m=basic('1562 island material %d'%i,c,.76 if i<3 else .33,.26 if i>=3 else 0.)
 n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF')
 if i<3:
  g=n.new('ShaderNodeNewGeometry');tex=n.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=8.;tex.inputs['Detail'].default_value=4.;l.new(g.outputs['Position'],tex.inputs['Vector']);t=n.new('ShaderNodeMixRGB');l.new(tex.outputs['Fac'],t.inputs[0]);t.inputs[1].default_value=(*(np.array(c)*.45),1);t.inputs[2].default_value=(*(np.minimum(np.array(c)*1.5,1)),1);l.new(t.outputs[0],b.inputs['Base Color']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.35;bump.inputs['Distance'].default_value=.06;l.new(tex.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
 imats.append(m)
def mesh0(name,V,F,M,mats):
 me=bpy.data.meshes.new(name);me.from_pydata(np.stack([V[:,0],-V[:,2],V[:,1]],1).tolist(),[],F.tolist());me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',np.asarray(M,'i4'));bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(me);bm.free();me.update()
 ob=bpy.data.objects.new(name,me);s.collection.objects.link(ob);return ob
island=mesh0('1562 coherent physical floral centerpiece',vv,ff,mi,imats)
# Actual tower polygons and physical band structure. Remove old generic
# exact map objects only in new candidate. Shared old scene not saved.
tdata=json.load(open(j/'ifc-night-facades-1556/ifc-night-1556-public.json'));bdata=json.load(open(j/'ifc-luminous-bands-1557/ifc-bands-1557-public.json'))['towers'];oldhide=[]
for z in tdata['towers']:
 for o0 in bpy.data.objects:
  if o0.name.startswith('solid east context '+z['mapWay']):
   o0.hide_render=True;oldhide.append(o0.name)
# Glass curtain face uses horizontal dark floor spandrels, narrow
# vertical mullions, and smooth reflective window glass. UV metric
# texture map controls actual static nighttime appearance only.
fmats=[];fnodes=[];daynodes=[];bandsm=basic('1562 IFC measured warm line extrusion',(.68,.56,.34),.32,.45);roof=basic('1562 IFC roof steel',(.25,.31,.34),.48,.3)
for z in tdata['faces']:
 a0=np.array(z['startXZ']);b0=np.array(z['endXZ']);L=np.linalg.norm(b0-a0);H=z['topY']-z['bottomY'];i=z['tower'];material=basic('1562 IFC curtain %d:%d'%(i,z['edgeIndex']),(.13,.25,.31),.22,.38);N=material.node_tree.nodes;Lk=material.node_tree.links;B=N.get('Principled BSDF');B.inputs['IOR'].default_value=1.45;uv=N.new('ShaderNodeTexCoord');sep=N.new('ShaderNodeSeparateXYZ');Lk.new(uv.outputs['UV'],sep.inputs[0])
 def stripe(v,pitch,w):
  x=mathnode(N,Lk,'FRACT',mathnode(N,Lk,'DIVIDE',v,pitch));return mathnode(N,Lk,'LESS_THAN',x,w)
 vx=mathnode(N,Lk,'MULTIPLY',sep.outputs['X'],L);vy=mathnode(N,Lk,'MULTIPLY',sep.outputs['Y'],H);sx=stripe(vx,1.42,.065);sy=stripe(vy,4.65,.10);gr=mathnode(N,Lk,'MAXIMUM',sx,sy);mix=N.new('ShaderNodeMixRGB');Lk.new(gr,mix.inputs[0]);mix.inputs[1].default_value=(.12,.23,.29,1);mix.inputs[2].default_value=(.39,.43,.44,1);Lk.new(mix.outputs[0],B.inputs['Base Color'])
 # Actual source alpha only; fallback remains physical. Use modest
 # source emission on night not an absolute light measurement.
 tex=N.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(j/'ifc-night-facades-1556'/z['textureFile']));tex.extension='CLIP';Lk.new(uv.outputs['UV'],tex.inputs['Vector']);em=N.new('ShaderNodeEmission');Lk.new(tex.outputs['Color'],em.inputs['Color']);em.inputs['Strength'].default_value=.72;mc=N.new('ShaderNodeMixShader');Lk.new(B.outputs[0],mc.inputs[1]);Lk.new(em.outputs[0],mc.inputs[2]);factor=mathnode(N,Lk,'MULTIPLY',tex.outputs['Alpha'],.0);node0=factor.node;Lk.new(factor,mc.inputs[0]);Lk.new(mc.outputs[0],N.get('Material Output').inputs[0]);# Archival source lower facade, single-view gate; keep as
 # diagnostic day material candidate. Other areas use physical glazing.
 daytex=N.new('ShaderNodeTexImage');daytex.image=bpy.data.images.load(str(j/'ifc-day-lower-1567'/f'tower-{i}-face-{z["edgeIndex"]:02d}-day-private.png'));daytex.extension='CLIP';Lk.new(uv.outputs['UV'],daytex.inputs['Vector']);dayem=N.new('ShaderNodeEmission');Lk.new(daytex.outputs['Color'],dayem.inputs['Color']);dayem.inputs['Strength'].default_value=.92;daymix=N.new('ShaderNodeMixShader');Lk.new(mc.outputs[0],daymix.inputs[1]);Lk.new(dayem.outputs[0],daymix.inputs[2]);fa=mathnode(N,Lk,'MULTIPLY',daytex.outputs['Alpha'],.0);Lk.new(fa,daymix.inputs[0]);Lk.new(daymix.outputs[0],N.get('Material Output').inputs[0]);daynodes.append(fa.node);fmats.append(material);fnodes.append(node0)
 # Physical wall quad, visible face normal toward exterior. UV (0,0)
 # corresponds to bottom-left; source image row0 is top.
 v0=np.array([[a0[0],z['bottomY'],a0[1]],[b0[0],z['bottomY'],b0[1]],[b0[0],z['topY'],b0[1]],[a0[0],z['topY'],a0[1]]]);me=bpy.data.meshes.new('1562 IFC glaze face');me.from_pydata(np.stack([v0[:,0],-v0[:,2],v0[:,1]],1).tolist(),[],[(0,1,2,3)]);me.update();me.materials.append(material);tx=me.uv_layers.new(name='metric façade atlas');tx.data.foreach_set('uv',[0,0,1,0,1,1,0,1]);oo=bpy.data.objects.new('1562 IFC tower %d face %d'%(i,z['edgeIndex']),me);s.collection.objects.link(oo)
# Roof slabs, and actual estimated floor light bands as narrow physical
# profile strips. Since exact roof outline taper remains unverified,
# retain mapped vertical footprint and architectural height.
VB=[];FB=[];MB=[]
def add0(v,f,m):
 n=len(VB);VB.extend(v);FB.extend([tuple(n+i for i in q)for q in f]);MB.extend([m]*len(f))
for i,q in enumerate(tdata['towers']):
 po=np.array(q['footprintXZ']);y0=-3.43;H=q['knownHeightM'];c=po.mean(0);k=len(VB);v=[[x,y0+H,z]for x,z in po]+[[c[0],y0+H,c[1]]];add0(v,[(len(po),j,(j+1)%len(po))for j in range(len(po))],1)
 for z in bdata[i]['bands']:
  h0=z['heightAboveGradeM'];y=y0+h0;dx=po-c;dx/=np.linalg.norm(dx,axis=1,keepdims=True);po0=po+dx*.13;N=len(po)
  v=[[x,y-.10,z0]for x,z0 in po0]+[[x,y+.10,z0]for x,z0 in po0]
  add0(v,[(j,(j+1)%N,(j+1)%N+N,j+N)for j in range(N)],0)
# triangulate bands/roof to one geometry.
FT=[];MT=[]
for f0,m in zip(FB,MB):
 for i in range(1,len(f0)-1):FT.append((f0[0],f0[i],f0[i+1]));MT.append(m)
bandObj=mesh0('1562 source constrained tower light lines',np.array(VB),np.array(FT),np.array(MT),[bandsm,roof])
# Ground light poles near ring: approximate white warm sources set to
# match actual photograph class, not a verified lux map.
lights=[]
for idx,t in enumerate(np.linspace(0,2*np.pi,10,endpoint=False)):
 p0=RC+55*np.array([np.cos(t),np.sin(t)]);ll=bpy.data.lights.new('1562 ring day/night lamp %02d'%idx,'AREA');ll.energy=3500;ll.color=(1.,.91,.78);ll.shape='DISK';ll.size=2.;o0=bpy.data.objects.new(ll.name,ll);s.collection.objects.link(o0);o0.location=world([p0[0],Y+5.4,p0[1]]);lights.append(o0)
# Mode lighting: physically visible measured night pattern, not arbitrary
# image theater. Correct Pearl daytime/night source color approximation.
night0=json.load(open(j/'pearl-night-colors-1550/pearl-night-colors-1550-public.json'))['magentaPaletteSRGB'];NIGHT={0:'shaft',1:'silverBowl',2:'glazedBand',3:'glazedBand',4:'glazedBand',6:'glazedBand',8:'shaft',9:'shaft',10:'brightNode',12:'antennaTip',13:'antennaTip',14:'shaft',16:'brightNode'}
def il(c):
 c=np.asarray(c);return tuple(np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4))
exec(compile((p/'add_ring_apple_mall_1577.py').read_text(),'apple_mall_1577','exec'))
def mode(night):
 b=s.world.node_tree.nodes.get('Background');b.inputs[0].default_value=(*il(night0['sky']['median']),1)if night else (.66,.77,.92,1);b.inputs[1].default_value=1.6 if night else .8;sunobj.hide_render=night
 for l0 in lights:l0.hide_render=not night
 for i,m in enumerate(imats):
  bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Emission Color'].default_value=(*pal[i],1.);bs.inputs['Emission Strength'].default_value=(4.5 if i==3 else 2.2 if i==4 else 3. if i==5 else .1 if i in (1,6) else 0.) if night else 0.
 b=bandsm.node_tree.nodes.get('Principled BSDF');b.inputs['Emission Color'].default_value=(1.,.73,.30,1);b.inputs['Emission Strength'].default_value=3.2 if night else 0.
 for n0 in fnodes:n0.inputs[1].default_value=.72 if night else 0.
 for n0 in daynodes:n0.inputs[1].default_value=0. if night else .85
 for i,m in enumerate(mm):
  bs=m.node_tree.nodes.get('Principled BSDF');key=NIGHT.get(i)
  if night and key:bs.inputs['Emission Color'].default_value=(*il(night0[key]['median']),1);bs.inputs['Emission Strength'].default_value=.9 if i!=10 else 1.25
  else:bs.inputs['Emission Strength'].default_value=0.
print('1562 towers and island',len(tdata['faces']),len(VB),len(FT),'hidden',oldhide,'island',len(vv),len(ff),flush=True)
s.cycles.samples=10;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.065;s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_persistent_data=False
rows=[];keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['aerial-improved-day','ring-eye-ifc-night','ring-holdout-night']
for key in keys:
 night=key.endswith('night');mode(night);mode1577(night);ob.hide_render=key.startswith('aerial')
 if key.startswith('aerial'):
  C1=np.array(fit['cameraCandidateXYZ']);fw=np.array(fit['cameraForwardCandidate']);lens=36*fit['parameters'][5]*35/35.7;sy=fit['parameters'][6]/1000.;roll=fit['parameters'][4]
 elif key=='ring-holdout-night':
  # Entire reserved 2026 source camera, never used for fitting. This
  # render is a genuine 3D projection in the same approximate pose.
  allq=json.load(open(j/'camera-registration-1505/journey-registered-poses-1505-private.json'));hold=[q for q in allq if q['sequence']=='r2KyS04ZVvRltxAJsOonIe' and q['role']=='appearance-reserve' and abs(np.linalg.norm(np.array(q['candidateCameraLocalM'],float)[[0,2]]-RC)-58.75)<4.25];q=hold[4];C1=np.array(q['candidateCameraLocalM'],float);C1[1]=8.67;fw=np.array([1063.,28.,93.])-C1;fw/=np.linalg.norm(fw);lens=36/(2*np.tan(np.deg2rad(48)));sy=0.;roll=0.;s.render.resolution_x=s.render.resolution_y=720
 else:
  C1=np.array([cx-30.,Y+1.65,cz-math.sqrt(R0*R0-30**2)]);fw=np.array([1063.,32.,93.])-C1;fw/=np.linalg.norm(fw);lens=18.;sy=0.;roll=0.;s.render.resolution_y=576
 cam=s.camera;cam.location=world(C1);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.rotation_euler.rotate_axis('Z',roll);cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=lens;cam.data.shift_x=0;cam.data.shift_y=sy;cam.data.clip_end=20000;s.render.filepath=str(O/(key+'.png'));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'actualRender':True,'cameraWorldM':C1.tolist(),'seconds':time.time()-t,'islandTriangleCount':len(ff),'towerFacadeCount':len(tdata['faces']),'sourceBandCounts':[q['bandCount']for q in bdata],'wholeReserveCamera':key=='ring-holdout-night','hiddenOldTowerObjects':oldhide+removed,'oldMaterialOverrides':oldOverride,'terrainCutFaces':cutFaces,'terrainCutAreaM2Approx':cutArea,'appleTriangles':len(aa['triangles']),'mallFaces':len(M['faces']),'limits':'Actual physical candidate. Central ornaments source-informed approximation; near buildings other than two IFC towers still generic, vehicle traffic/crowds not represented. Night color atlas limited; exact IFC taper and calibrated photometry unresolved.'};rows.append(row);(O/'report-1577-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
