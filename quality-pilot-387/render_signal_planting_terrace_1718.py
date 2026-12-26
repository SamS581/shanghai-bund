"""Source-fit lawn/hedge top and detailed physical greenery; bounded inferred
structural backing to avoid floating grass. Not surveyed foundation or new route.
Visual validation of actual upper promenade views required."""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';P=J/'signal-north-planting-border-candidate';S=J/'signal-north-planting-support-candidate';O=J/'signal-planting-terrace-render-1718';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera;dg=bpy.context.evaluated_depsgraph_get();g=json.load(open(P/'north-planting-border-public.json'));det=json.load(open(P/'north-planting-detail-public.json'));origin=np.array(g['originXZ']);D=np.array(g['directionXZ']);N=np.array(g['normalXZ']);s0,s1=g['stationRangeM'];oh,ol=g['hedgeGrassEdgeOffset'],g['promenadeGrassEdgeOffset'];Y=g['grassY']
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def xyz(a,b,y):
 x=origin+D*a+N*b;return [float(x[0]),float(y),float(x[1])]
def raydown(a,b,y):
 p=w(xyz(a,b,y));h,q,n,idx,ob,M=s.ray_cast(dg,p,Vector((0,0,-1)),distance=12)
 return (float(q.z),ob.name) if h else (None,None)
rep={'limits':'Top/plant row bounded from multi-view source, detailed leaves/grass physical artistic approximation. Hidden full foundation shape and sides are inferred from current lower terrain ray support and measured top. Thin visible near path fascia inferred only where existing upper path support rays valid. No walkway expansion, no independently measured lower retaining wall.','foundation':{},'actualViews':[]}
def mat(name,rgb,rough=.85,bump=0.):
 m=bpy.data.materials.new('1718 '+name);m.use_nodes=True;nodes=m.node_tree.nodes;li=m.node_tree.links;b=next(n for n in nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough
 if bump:
  pos=nodes.new('ShaderNodeNewGeometry');noise=nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=65.;noise.inputs['Detail'].default_value=2.0;li.new(pos.outputs['Position'],noise.inputs[0]);r=nodes.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(*(np.array(rgb)*.72),1);r.color_ramp.elements[1].color=(*(np.array(rgb)*1.15),1);li.new(noise.outputs['Fac'],r.inputs[0]);li.new(r.outputs['Color'],b.inputs['Base Color']);bn=nodes.new('ShaderNodeBump');bn.inputs['Distance'].default_value=bump;bn.inputs['Strength'].default_value=.65;li.new(noise.outputs['Fac'],bn.inputs['Height']);li.new(bn.outputs['Normal'],b.inputs['Normal'])
 return m,b
mats=[]
for i,row in enumerate(det['materials']):
 m,b=mat(row['name'],row['rgb'],row['roughness'])
 if i<10:b.inputs['Subsurface Weight'].default_value=.04;b.inputs['Sheen Weight'].default_value=.025
 mats.append(m)
stone,_=mat('inferred warm-neutral bounded retaining support',[.22,.23,.22],.83,.0013);soil,_=mat('inferred hidden soil beneath crown',[.065,.048,.024],.92,.0013)
objs=[]
def mesh(name,V,F,M,mats,UV=None):
 m=bpy.data.meshes.new(name);m.from_pydata([w(v)for v in V],[],np.asarray(F).tolist());m.update();ob=bpy.data.objects.new(name,m);s.collection.objects.link(ob)
 for ma in mats:m.materials.append(ma)
 for p,k in zip(m.polygons,M):p.material_index=int(k)
 if UV is not None:
  u=m.uv_layers.new(name='source-local metres')
  for p,vv in zip(m.polygons,UV):
   for k,v in zip(p.loop_indices,vv):u.data[k].uv=v
 objs.append(ob);return ob
def imp(name,path,mats):
 a=np.load(path);return mesh(name,a['V'],a['F'],a['M'],mats,a['UV'])
# Bounded solid infill under entire top and observed shrub envelope, no surrounding extrapolation.
# Sample actual underlying existing low mapped terrain from below the current upper level.
# Back extent is only inferred hedge crown footprint; no claimed survey.
front=ol+.10;back=g['crownCenterOffset']+(g['crownCenterOffset']-oh)+.02;station=np.linspace(s0,s1,19);V=[];F=[];M=[];support=[]
for a in station:
 for b in (front,back):
  bottom,ob=raydown(a,b,Y-1.35)
  if bottom is None:raise RuntimeError('No mapped terrain support beneath inferred foundation')
  assert bottom<Y-.45,(a,b,bottom)
  V.append(xyz(a,b,Y-.015 if b==back else Y-.075));V.append(xyz(a,b,bottom-.05));support.append({'station':float(a),'offset':float(b),'baseY':bottom,'object':ob})
for i in range(len(station)-1):
 k=4*i;l=k+4
 def quad(a,b,c,d,m):F.extend([(a,b,c),(a,c,d)]);M.extend([m,m])
 quad(k,k+2,l+2,l,1);quad(k+1,l+1,l+3,k+3,0);quad(k,l,l+1,k+1,0);quad(k+2,k+3,l+3,l+2,0)
for k,flip in [(0,False),(4*(len(station)-1),True)]:
 q=[k,k+1,k+3,k+2];q=q[::-1]if flip else q;F.extend([(q[0],q[1],q[2]),(q[0],q[2],q[3])]);M.extend([0,0])
V=np.asarray(V);F=np.asarray(F);vol=float(np.sum(np.einsum('ij,ij->i',V[F[:,0]],np.cross(V[F[:,1]],V[F[:,2]])))/6)
if vol<0:F=F[:,::-1]
from collections import Counter
edges=Counter(tuple(sorted((int(a),int(b))))for f in F for a,b in zip(f,np.roll(f,-1)));assert all(c==2 for c in edges.values())
mesh('1718 inferred closed foundation under measured planted border',V,F,M,[stone,soil]);rep['foundation']={'frontOffset':front,'inferredBackOffset':back,'stationSpan':[s0,s1],'triangles':len(F),'baseSampleCount':len(support),'baseYRange':[min(q['baseY']for q in support),max(q['baseY']for q in support)],'boundedSolidVolumeApproxM3':abs(vol),'allEdgesTwice':True,'samples':support}
imp('1718 detailed source-fit grass surface',P/'north-lawn-detailed-unselected.npz',mats);imp('1718 detailed source-fit six shrub crowns',P/'north-hedge-detailed-unselected.npz',mats);imp('1718 inferred near-path fascia only',S/'north-lawn-near-path-fascia-inferred-unselected.npz',[stone])
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
hits=[]
for a in np.linspace(s0+.1,s1-.1,18):
 for b in np.linspace(ol+.08,oh-.08,6):
  y,nm=raydown(a,b,Y+.5);hits.append((y,nm))
rep['postTopRayHitCounts']=dict(Counter(nm for y,nm in hits));rep['topRayDeviationMedianM']=float(np.median([abs(y-Y)for y,nm in hits if y is not None]))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.11;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
def look(C,T,W,H,lens):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=lens;s.render.resolution_x=W;s.render.resolution_y=H
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'planting-render-public.json').write_text(json.dumps(rep,indent=2))
rows={r['id']:r for r in json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'))};r2=rows['2248926842645933'];assert r2['role']=='appearance-reserve'
cA=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'][0]['xyz'];cB=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'][1]['xyz'];ct=[176.1,-1.0,495.];ct2=[177.7,-1.0,500.];Ca=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
tests=[('independent2',r2['candidateCameraLocalM'],[153.,16.,500.],800,650,36*410/800),('eyeA',cA,ct,900,600,25),('eyeB',cB,ct2,900,600,25)]
for label,C,T,W,H,lens in tests:
 look(C,T,W,H,lens)
 for tag,enabled in [('baseline',False),('candidate',True)]:
  for ob in objs:ob.hide_render=not enabled
  render(label+'-'+tag)
# Lower street diagnostic explicitly outside current promoted walk, check visible inferred foundation artifact.
q=next(z for z in json.load(open(J/'signal-local-ground-audit-1715/near-ground-audit-public.json'))['cameraDiagnostics']if z['name']=='mapped-footway');look(q['xyz'],[170.,-1.8,497.],800,533,30);render('lower-street-diagnostic-candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-planting-terrace-candidate-1718.blend'))
