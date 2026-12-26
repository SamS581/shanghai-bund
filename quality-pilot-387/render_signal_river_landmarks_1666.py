"""Actual west-bank river-facing candidate using prior measured skyline
landmark geometry, not any visitor route on the Pudong side. No 2D
skyline background; distant context remains incomplete."""
import bpy,numpy as np,json,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-river-landmarks-actual-1666';O.mkdir(exist_ok=True);s=bpy.context.scene
src=(p/'render_signal_compact_context_1651.py').read_text();exec(compile(src[src.index('def world('):src.index('# World grade backing')],'geometry helpers','exec'))
D=J/'pearl-tower-physical-1546';T=json.load(open(D/'pearl-tower-1546-public.json'));a=np.load(D/'pearl-tower-1546-mesh.npz');V=a['V'];F=[];M=[]
for face,mi in zip(a['F'],a['M']):
 f=face[face>=0]
 for j in range(1,len(f)-1):F.append([f[0],f[j],f[j+1]]);M.append(mi)
pal=[(.48,.46,.42),(.54,.56,.57),(.17,.045,.065),(.23,.065,.085),(.11,.029,.045),(.12,.20,.20),(.54,.56,.58),(.72,.73,.74),(.37,.38,.37),(.16,.065,.05),(.78,.81,.84),(.8,.93,.92),(.57,.59,.60),(.5,.055,.045),(.33,.32,.30),(.45,.12,.42),(.67,.48,.16),(.29,.34,.30)]
mats=[m0('1666 Pearl physical '+str(i),c,.43 if i in (0,1,6,7,8,12)else .28,.18)for i,c in enumerate(pal)]
for i in (2,3,4,9,13,15):
 b=mats[i].node_tree.nodes.get('Principled BSDF');b.inputs['Emission Color'].default_value=(.72,.035,.24,1);b.inputs['Emission Strength'].default_value=.28
pearl=mesh('1666 source-constrained complete Pearl Tower',V,F,M,mats)
for f in pearl.data.polygons:
 if f.material_index in (0,1,2,3,4,12,13):f.use_smooth=True
# Previously verified physical landmark shells and upper surfaces from
# existing old west-shore project; selectively append, not full giant scene.
names=['measured upperLandmarks','Shanghai Tower physical lower shell','SWFC physical lower shell','Jin Mao physical stepped lower tier']+[f'Jin Mao physical stepped lower tier.{i:03}'for i in range(1,10)]
with bpy.data.libraries.load(str(p/'quality-pilot-959-composed-WIP.blend'),link=False)as (aa,bb):bb.objects=[n for n in names if n in aa.objects]
known=[o for o in bb.objects if o];bounds=[]
for ob in known:
 s.collection.objects.link(ob);ob.hide_render=False;ob.hide_set(False)
 if ob.name in ('Shanghai Tower physical lower shell','SWFC physical lower shell','Jin Mao physical stepped lower tier'):
  v=np.array([tuple(ob.matrix_world@Vector(z))for z in ob.bound_box]);xz=np.c_[v[:,0],-v[:,1]];bounds.append((ob.name,xz.min(0)-3,xz.max(0)+3))
# Physical IFC twin source mapped footprints with approximate curtain
# wall panels and dusk window variation, no exact lighting program.
I=json.load(open(J/'ifc-night-facades-1556/ifc-night-1556-public.json'));window=m0('1666 IFC dusk reflective curtain wall',(.18,.26,.31),.22,.24);n=window.node_tree.nodes;l=window.node_tree.links;b=n.get('Principled BSDF');g=n.new('ShaderNodeNewGeometry');t=n.new('ShaderNodeTexNoise');t.inputs['Scale'].default_value=.24;t.inputs['Detail'].default_value=1.5;l.new(g.outputs['Position'],t.inputs[0]);mx=n.new('ShaderNodeMixRGB');mx.inputs[1].default_value=(.10,.15,.19,1);mx.inputs[2].default_value=(.29,.38,.44,1);l.new(t.outputs['Fac'],mx.inputs[0]);l.new(mx.outputs[0],b.inputs['Base Color'])
IV=[];IF=[];IM=[]
for q in I['towers']:
 poly=np.array(q['footprintXZ']);height=float(q['knownHeightM']);bottom=-3.43;n0=len(poly);j=len(IV);IV.extend([[x,bottom,z]for x,z in poly]+[[x,bottom+height,z]for x,z in poly]);bounds.append(('IFC '+q['mapWay'],poly.min(0)-2,poly.max(0)+2))
 for k in range(n0):
  r=(k+1)%n0;IF.extend([[j+k,j+r+n0,j+r],[j+k,j+k+n0,j+r+n0]]);IM.extend([0,0])
 for k in range(1,n0-1):IF.append([j+n0,j+n0+k,j+n0+k+1]);IM.append(0)
ifc=mesh('1666 source mapped IFC twin physical bodies',IV,IF,IM,[window])
# Remove only close named mapped-proxy duplicate faces.
city=bpy.data.objects['1651 mapped city proxy context'];old=city.data;V=np.array([v.co[:]for v in old.vertices]);F=np.array([f.vertices[:]for f in old.polygons]);M=np.array([f.material_index for f in old.polygons]);mid=V[F].mean(1);xz=np.c_[mid[:,0],-mid[:,1]];mask=(np.linalg.norm(xz-np.array(T['axisXZ']),axis=1)<30)&(mid[:,2]>35);drop={'Pearl':int(mask.sum())}
for name,lo,hi in bounds:
 r=((xz>=lo)&(xz<=hi)).all(1);drop[name]=int(r.sum());mask|=r
keep=~mask;me=bpy.data.meshes.new('1666 remove exact named skyline proxies');me.from_pydata(V.tolist(),[],F[keep].tolist());me.update()
for m in old.materials:me.materials.append(m)
me.polygons.foreach_set('material_index',M[keep].astype('i4'));city.data=me
# More physical river reflectance and two scales of water ripples.
terr=bpy.data.objects['1656 continuous graded mapped terrain'];water=next(m for m in terr.data.materials if 'Huangpu water' in m.name);n=water.node_tree.nodes;l=water.node_tree.links;b=n.get('Principled BSDF');b.inputs['Base Color'].default_value=(.038,.057,.069,1);b.inputs['Roughness'].default_value=.19;b.inputs['Metallic'].default_value=0.;b.inputs['IOR'].default_value=1.333
g=n.new('ShaderNodeNewGeometry');no=n.new('ShaderNodeTexNoise');no.inputs['Scale'].default_value=.68;no.inputs['Detail'].default_value=3.;l.new(g.outputs['Position'],no.inputs[0]);bu=n.new('ShaderNodeBump');bu.inputs['Distance'].default_value=.15;bu.inputs['Strength'].default_value=.45;l.new(no.outputs['Fac'],bu.inputs['Height']);fine=n.new('ShaderNodeTexNoise');fine.inputs['Scale'].default_value=5.8;fine.inputs['Detail'].default_value=2.;l.new(g.outputs['Position'],fine.inputs[0]);b2=n.new('ShaderNodeBump');b2.inputs['Distance'].default_value=.024;b2.inputs['Strength'].default_value=.35;l.new(fine.outputs['Fac'],b2.inputs['Height']);l.new(bu.outputs[0],b2.inputs['Normal']);l.new(b2.outputs[0],b.inputs['Normal'])
U=np.load(J/'west-full-ground-hires-1573/full-west-ground-mesh-private.npz');vv=U['V'].reshape(len(U['stations']),len(U['lateral']),3);ss=U['stations'];q=np.array([np.interp(245,ss,vv[:,16,i])for i in range(3)]);q[1]+=.035
cam=s.camera;c=q+[0,1.65,0];target=np.array([1110.,85.,100.]);cam.location=world(c);cam.rotation_euler=(world(target)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24.;cam.data.clip_end=5000
s.render.resolution_x=900;s.render.resolution_y=600;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.cycles.use_denoising=False;s.render.use_persistent_data=False;s.render.filepath=str(O/'west-eye-river-dusk.png');st=time.time();bpy.ops.render.render(write_still=True)
rep={'actualWalkingHeightCameraXYZ':c.tolist(),'targetXYZ':target.tolist(),'preservedPhysicalUpperLandmarkObjects':[o.name for o in known],'pearlTriangles':len(pearl.data.polygons),'ifcTriangles':len(ifc.data.polygons),'namedMappedDuplicateFacesRemoved':drop,'actualRenderSeconds':time.time()-st,'limits':'Physical skyline landmarks from prior measured candidate geometry, approximate lower bodies and materials, missing city context and river details still expected. No source panorama backdrop or Pudong route development. River ripples are authored physically, not surveyed.'};(O/'river-landmarks-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-river-1666.blend'))
