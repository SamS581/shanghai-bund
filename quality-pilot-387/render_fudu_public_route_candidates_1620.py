"""Actual physical Fudu isolated waterfront / public-bypass visual
candidates. Known plan geometry, explicitly hypothesized grades,
disconnected intervals; no certified real-world route or access."""
import bpy,math,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_bridge_source_cleanup_1597.py').read_text();exec(compile(src.split('bpy.context.view_layer.update();dg=')[0],'bridge1597','exec'))
J=p/'journey-expansion-1493';D2=J/'pudong-fudu-waterfront-ground-candidate';D3=J/'pudong-paulaner-pavilion-candidate';D4=J/'pudong-paulaner-public-bypass-candidate';O=J/'fudu-actual-1620';O.mkdir(exist_ok=True)
a=json.load(open(D2/'fudu-waterfront-ground-public.json'));ap=json.load(open(D3/'paulaner-mapped-pavilion-public.json'));ab=json.load(open(D4/'public-pavilion-bypass-rounded-public.json'))
# Exact polygon difference of overlapping candidate ground, water kept.
T=np.load(D2/'clip-1618/fudu-terrain-exact-difference.npz');oldmesh=to.data;tm=list(oldmesh.materials);bpy.data.objects.remove(to,do_unlink=True);bpy.data.meshes.remove(oldmesh);to=import_mesh(T,'1620 broad terrain clipped only under four lower candidate blocks',tm)
# Only exact restaurant pavilion proxy, not adjacent block or route.
exact=[];way=ap['osmBuildingWay'];ov=ap['overtureBuildingID']
for pref in ['solid east context ','solid building ']:
 for id0 in [way,ov,'ovt-'+ov]:
  ob=bpy.data.objects.get(pref+id0)
  if ob:ob.hide_render=True;exact.append(ob.name)
# Broad generic city exact mapped pavilion footprint.
B=np.load(J/'elevated-city-1506/elevated-buildings-1510-mesh.npz');V0=B['V'];F0=B['F'];M0=B['M'];X=V0[:,[0,2]];poly=np.array(ap['exactFootprintXZ'])
ii=np.flatnonzero((X>=poly.min(0)-.8).all(1)&(X<=poly.max(0)+.8).all(1)&(V0[:,1]<40));points=X[ii];x,z=points.T;inside=np.zeros(len(x),bool);di=np.full(len(x),np.inf)
for v1,v2 in zip(poly,np.roll(poly,-1,axis=0)):
 dv=v2-v1;tt=np.clip(((points-v1)*dv).sum(1)/max((dv*dv).sum(),1e-12),0,1);di=np.minimum(di,np.linalg.norm(points-v1-tt[:,None]*dv,axis=1));inside^=((v1[1]>z)!=(v2[1]>z))&(x<(v2[0]-v1[0])*(z-v1[1])/(v2[1]-v1[1]+1e-12)+v1[0])
m=np.zeros(len(X),bool);m[ii]=inside|(di<.7);remove=m[F0].all(1);nr=int(remove.sum())
if nr:
 old=bo;oldmesh=old.data;bm=list(oldmesh.materials);bpy.data.objects.remove(old,do_unlink=True);bpy.data.meshes.remove(oldmesh);bo=import_mesh({'V':V0,'F':F0[~remove],'M':M0[~remove]},'1620 broad exact pavilion overlap removed',bm,True)
del B,V0,F0,M0,X,remove,T
def physical(group,matspec):
 out=[]
 for q in matspec:
  col=q['rgb'];mat=basic('1620 '+group+' '+q['name'],col,q['roughness'],q.get('metallic',0));nodes=mat.node_tree.nodes;links=mat.node_tree.links;bs=nodes.get('Principled BSDF')
  name=q['name'].lower()
  if any(k in name for k in ('stone','paver','granite','basalt','stucco','grass','asphalt','earth','tile roof')):
   tex=nodes.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=180 if any(x in name for x in ('stone','paver','granite','basalt')) else 35;tex.inputs['Detail'].default_value=3.
   geo=nodes.new('ShaderNodeNewGeometry');links.new(geo.outputs['Position'],tex.inputs['Vector']);mix=nodes.new('ShaderNodeMixRGB');links.new(tex.outputs['Fac'],mix.inputs[0]);mix.inputs[1].default_value=(*(np.array(col)*.78),1);mix.inputs[2].default_value=(*(np.minimum(np.array(col)*1.13,1)),1);links.new(mix.outputs['Color'],bs.inputs['Base Color'])
   bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.23;bump.inputs['Distance'].default_value=.0015 if 'stone'in name or 'paver'in name else .006;links.new(tex.outputs['Fac'],bump.inputs['Height']);links.new(bump.outputs[0],bs.inputs['Normal'])
  out.append(mat)
 return out
def meshload(file,name,mats):
 A=np.load(file);V=A['vertices'];F=A['triangles'].astype('i4');M=A['material_ids'].astype('i4');Vxyz=np.stack([V[:,0],-V[:,2],V[:,1]],1).astype('f4');me=bpy.data.meshes.new(name);me.vertices.add(len(V));me.vertices.foreach_set('co',Vxyz.ravel());me.loops.add(F.size);me.loops.foreach_set('vertex_index',F.ravel());me.polygons.add(len(F));me.polygons.foreach_set('loop_start',np.arange(len(F),dtype='i4')*3);me.polygons.foreach_set('loop_total',np.full(len(F),3,'i4'));me.update(calc_edges=False)
 for mat in mats:me.materials.append(mat)
 me.polygons.foreach_set('material_index',M);o=bpy.data.objects.new(name,me);s.collection.objects.link(o);return {'name':name,'triangles':len(F)}
mats=physical('lower',a['materials']);new=[]
for file,name in [('lower-platform-substrate.npz','1620 four lower local substrates'),('lower-platform-stone-pavers.npz','1620 four reconstructed candidate stone surfaces'),('lower-platform-mapped-seawall.npz','1620 mapped seawall candidate'),('lower-platform-historical-style-rail-unselected.npz','1620 evidence-guided optional railing'),('sentinel-supported-greenbelt-slope-unselected.npz','1620 coarse satellite-supported optional grass patches')]:
 new.append(meshload(D2/file,name,mats))
new.append(meshload(D3/'paulaner-mapped-single-storey-candidate.npz','1620 named Paulaner source-informed exterior',physical('pavilion',ap['materials'])))
new.append(meshload(D4/'upper-291m-segregated-greenway-rounded-level-hypothesis.npz','1620 rounded mapped upper public bypass candidate',physical('upper bypass',ab['materials'])))
# Actual geometry floor rays at local candidate surface, not access or whole walk validation.
for obj in bpy.context.scene.objects:
 if obj.hide_render:
  try:obj.hide_set(True)
  except RuntimeError:pass
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();checks={}
nav=np.load(D2/'lower-platform-navigation-samples.npz');q1=nav['samplesXZ'];yy=float(nav['candidateY']);up=np.load(D4/'upper-291m-greenway-rounded-centerline.npz')
def surface(q0,y):
 hit,pt,n,i,obj,_=s.ray_cast(dg,world([q0[0],y+1.65,q0[1]]),Vector((0,0,-1)),distance=2.2);return {'hit':obj.name if hit else 'no-hit','Y':float(pt.z)if hit else None}
for key,Q,Y in [('lower',q1,yy),('upper',up['xz'],float(up['Y'][0]))]:
 z=[]
 for i in np.linspace(0,len(Q)-1,37).astype(int):z.append({'xz':Q[i].tolist(),**surface(Q[i],Y)})
 checks[key]=z
rep={'newCandidates':new,'hiddenPavilionExactObjects':exact,'broadPavilionOldTrianglesRemoved':nr,'terrainClip':json.load(open(D2/'clip-1618/terrain-difference-public.json')),'actualFloorRayChecks':checks,'limits':'Plan-constrained disconnected candidates; lower and upper grade hypotheses and 29.385m connector unresolved. Optional foliage broad cover and rail modeled approximations. Not an accepted continuous or real-world accessed route.'};(O/'audit-1620-public.json').write_text(json.dumps(rep,indent=2));print({**rep,'actualFloorRayChecks':{k:{'total':len(v),'candidateHits':sum(x['hit'].startswith('1620')for x in v)}for k,v in checks.items()}},flush=True)
# Render two distinct viewpoints, same candidate no imagined connection.
i=max(a['disconnectedIntervals'],key=lambda q:q['supportedLengthM']);L=np.array(i['footwayCenterlineXZ']);U=up['xz'];defi=len(L)//2;defu=40
cases={'lower-physical-day':(L,defi,yy),'upper-public-bypass-day':(U,defu,float(up['Y'][0]))};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases);rows=[]
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.075
for key in keys:
 A,ix,Y=cases[key];P0=A[ix];dv=A[min(ix+20,len(A)-1)]-P0;C0=np.array([P0[0],Y+1.65,P0[1]]);fw=np.array([dv[0],-.12*np.linalg.norm(dv),dv[1]]);fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23.;cam.data.shift_x=cam.data.shift_y=0.;s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'cameraWorldM':C0.tolist(),'actualRender':True,'seconds':time.time()-t});rep['renders']=rows;(O/'audit-1620-public.json').write_text(json.dumps(rep,indent=2));print(rows[-1],flush=True)
