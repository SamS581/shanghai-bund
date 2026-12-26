"""Reference-statistics-informed night view from the 118F candidate.
Actual metric footprint context and separately measured Pearl structure;
night illumination is an inferred physical appearance experiment, not exact
building-specific light choreography. No source pixels projected."""
import bpy,bmesh,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_shanghai_fixture_materials_1632.py').read_text();exec(compile(src.split("if 'fixture-after'in sys.argv")[0].replace("O=D7/'actual-1632'","O=D7/'actual-1636-setup'"),'fixture_base','exec'));O=D7/'actual-1636-night';O.mkdir(exist_ok=True)
R=json.load(open(D7/'night-brightness-reference-1636-public.json'))
# Use a validated walking-eye camera with a downward angle, where the
# high-altitude river and skyline are visible. Not the archival camera.
q1=json.load(open(J/'shanghai-118f-single-skin-candidate/shanghai-118f-single-skin-public.json'));ca=q1['cameras']['northwest-wide'];CN=np.array(ca['cameraWorldM']);fwN=np.array(ca['forwardWorld']);cam=s.camera;cam.location=world(CN);cam.rotation_euler=world(fwN).to_track_quat('-Z','Y').to_euler();cam.data.lens=36/(2*math.tan(math.radians(ca['horizontalFovDeg'])/2));cam.data.sensor_width=36;cam.data.clip_end=20000
# Keep the daytime physical geometry; replace exact old Pearl shell with
# previously tested source-constrained metric candidate in this local view.
td=J/'pearl-tower-physical-1536';T=json.load(open(td/'pearl-tower-1536-public.json'));A=np.load(td/'pearl-tower-1536-mesh.npz');hidden=[]
for ob0 in s.objects:
 if ob0.name=='measured pearlLandmark' or ob0.name.startswith('Pearl support pier'):
  ob0.hide_render=True;hidden.append(ob0.name)
pal=[(.48,.46,.42),(.54,.56,.57),(.17,.045,.065),(.23,.065,.085),(.11,.029,.045),(.12,.20,.20),(.54,.56,.58),(.72,.73,.74),(.37,.38,.37),(.16,.065,.05),(.78,.81,.84),(.8,.93,.92),(.57,.59,.60),(.5,.055,.045),(.33,.32,.30),(.45,.12,.42),(.67,.48,.16),(.29,.34,.30)]
nightEm={0:((.82,.034,.53),.19),1:((.18,.13,.23),.06),2:((.10,.30,1.),.10),3:((.06,.18,.69),.10),4:((.09,.22,.72),.08),9:((.82,.027,.48),.27),10:((.45,.66,1),3.0),12:((.51,.24,.35),.14),13:((.76,.015,.026),.25),15:((.6,.12,.8),.85),16:((1.,.67,.14),.7)}
mm=[]
for i,c in enumerate(pal):
 m=basic('1636 Pearl material %02d'%i,c,.62 if i in [0,8,14,17] else .25,.4 if i in [1,6,7,12,13,16] else .05);b=m.node_tree.nodes.get('Principled BSDF');co,e=nightEm.get(i,((0,0,0),0));b.inputs['Emission Color'].default_value=(*co,1);b.inputs['Emission Strength'].default_value=e;m.cycles.emission_sampling='NONE';mm.append(m)
V=A['V'];xyz=np.stack([V[:,0],-V[:,2],V[:,1]],1);F=[tuple(x[x>=0])for x in A['F']];me=bpy.data.meshes.new('1636 verified physical Pearl structure');me.from_pydata(xyz.tolist(),[],F);me.update()
for m in mm:me.materials.append(m)
me.polygons.foreach_set('material_index',A['M'].astype('i4'));bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(me);bm.free();me.update();ob=bpy.data.objects.new('1636 measured Pearl candidate exterior',me);s.collection.objects.link(ob)
for poly in me.polygons:
 if poly.material_index in [0,1,2,3,4,12,13]:poly.use_smooth=True
# Historical far-city crops: .072-.145 bright pixel fraction; actual near
# decorative landmark facades much brighter. Use small coherent window groups
# only on the abstract mapped city materials, retain original named assets.
# No invented per-building timed light program.
nightair=(.009,.012,.022);n=grp.nodes
for node in n:
 if node.type=='EMISSION':node.inputs[0].default_value=(*nightair,1)
 if node.type=='MATH' and node.operation=='MULTIPLY' and not node.inputs[1].is_linked and abs(node.inputs[1].default_value+beta)<1e-7:node.inputs[1].default_value=-.000105
for node in list(s.world.node_tree.nodes):
 if node.type=='BACKGROUND':node.inputs[0].default_value=(.018,.024,.041,1);node.inputs[1].default_value=.45 if node.name=='Background' else .8
for o0 in s.objects:
 if o0.type=='LIGHT':o0.hide_render=True
# Window bands in broad physical geometry: source colors are statistical
# cues. Use a per-column/per-floor hash and slowly varying district occupancy.
mods=[]
for m in bpy.data.materials:
 if not m.name.startswith('1512 context facade ') or not m.use_nodes:continue
 n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');mi=next((x for x in n if x.type=='MIX_RGB' and x.inputs[0].is_linked),None)
 if not mi:continue
 w0=mi.inputs[0].links[0].from_socket;geo=n.new('ShaderNodeNewGeometry');scaled=n.new('ShaderNodeVectorMath');scaled.operation='MULTIPLY';scaled.inputs[1].default_value=(1/2.6,1/2.6,1/3.3);l.new(geo.outputs['Position'],scaled.inputs[0]);floor0=n.new('ShaderNodeVectorMath');floor0.operation='FLOOR';l.new(scaled.outputs[0],floor0.inputs[0]);white=n.new('ShaderNodeTexWhiteNoise');l.new(floor0.outputs[0],white.inputs['Vector']);district=n.new('ShaderNodeTexNoise');district.inputs['Scale'].default_value=.021;district.inputs['Detail'].default_value=1.;l.new(geo.outputs['Position'],district.inputs['Vector']);threshold=mathnode(n,l,'ADD',.57,mathnode(n,l,'MULTIPLY',district.outputs['Fac'],.22));lit=mathnode(n,l,'GREATER_THAN',white.outputs['Value'],threshold);bright=mathnode(n,l,'MULTIPLY',w0,lit);variation=mathnode(n,l,'ADD',.55,mathnode(n,l,'MULTIPLY',white.outputs['Value'],1.2));st=mathnode(n,l,'MULTIPLY',bright,variation);l.new(st,b.inputs['Emission Strength']);mx=n.new('ShaderNodeMixRGB');l.new(district.outputs['Fac'],mx.inputs[0]);mx.inputs[1].default_value=(.9,.53,.24,1);mx.inputs[2].default_value=(.47,.65,.88,1);l.new(mx.outputs[0],b.inputs['Emission Color']);m.cycles.emission_sampling='NONE';mods.append(m.name)
# Low, continuous road luminance is an inferred aggregate; not road light
# positions or traffic. Keep river dark and avoid a uniformly emissive city.
for m in bpy.data.materials:
 if m.name.startswith('1512 inferred width road asphalt'):
  b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Emission Color'].default_value=(.32,.15,.045,1);b.inputs['Emission Strength'].default_value=.035;m.cycles.emission_sampling='NONE'
# Pearl's atmosphere applies the same direct-view transmission approximation.
for m in mm:
 n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output');old=out.inputs['Surface'].links[0].from_socket;x=n.new('ShaderNodeGroup');x.node_tree=grp;l.new(old,x.inputs['Existing Surface']);l.new(x.outputs['Atmosphere Surface'],out.inputs['Surface'])
for mt in bpy.data.materials:
 if mt.use_nodes:
  for node in mt.node_tree.nodes:
   if node.type=='GROUP' and node.node_tree==grp:node.inputs['Camera Position'].default_value=cam.location
# Several local, recessed warm-white fixtures in the observed historical
# room type. Positions are interpreted, not surveyed or exact count.
a=np.load(J/'shanghai-118f-single-skin-candidate/shanghai-118f-nav-candidate.npz');c=a['walk_centerline'];lights=[];pi=ca['panel']
for off in range(-5,6,2):
 i=(pi+off)%144;xx,zz=c[i];l0=bpy.data.lights.new('1636 estimated ceiling light','AREA');l0.energy=9.;l0.color=(1.,.83,.67);l0.shape='DISK';l0.size=.22;ob0=bpy.data.objects.new(l0.name,l0);s.collection.objects.link(ob0);ob0.location=world([xx,q1['ceilingY']-.13,zz]);ob0.rotation_euler=(0.,0.,0.);lights.append(i)
rep={'camera':ca,'actualPearlTriangles':sum(len(x)-2 for x in F),'oldExactPearlObjectsHidden':hidden,'abstractFacadeMaterialsWithGridSparseIllumination':mods,'historicalMeasuredFarBrightFractionsAbove025':[R['regions'][k]['brightFractionAbove025']for k in ['far-west-illuminated-city','far-east-illuminated-city']],'estimatedLocalInteriorLightPanels':lights,'sourceNightAirlightCandidateLinear':nightair,'approximateNightExtinctionPerM':.000105,'limits':'Historic source brightness statistics inform approximate inferred lighting only; no exact real current windows, night weather, reflections, traffic or per-building lighting programs. No source texture or photo pixels used. Candidate view, not certified route.'};(O/'night-integration-public.json').write_text(json.dumps(rep,indent=2));print('1636 night',len(mods),len(F),len(lights),flush=True)
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.samples=20;s.cycles.adaptive_threshold=.07;s.cycles.use_denoising=False;s.render.filepath=str(O/'northwest-night.png');t=time.time();bpy.ops.render.render(write_still=True);rep['actualRender']=True;rep['seconds']=time.time()-t;(O/'night-integration-public.json').write_text(json.dumps(rep,indent=2))
