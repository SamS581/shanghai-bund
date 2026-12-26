"""Actual refined ring-road, source-informed night light and corrected
glass aperture physical views. Candidate scene only, original base
unchanged. Roads based on mapped grass island + corroborated paint."""
import bpy,json,math,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';j=p/'journey-expansion-1493';s0=(p/'render_pearl_physical_shared_1537.py').read_text().split('# Same approximate source aerial camera')[0]
s0=s0.replace("td=j/'pearl-tower-physical-1536'","td=j/'pearl-tower-physical-1546'").replace("pearl-tower-1536-public.json","pearl-tower-1546-public.json").replace("pearl-tower-1536-mesh.npz","pearl-tower-1546-mesh.npz").replace("out=td/'actual-1537'","out=td/'actual-1551'")
exec(compile(s0,'refined_shared_physical','exec'))
road=json.load(open(j/'ring-road-geometry-1545/mapped-roundabout-1545-public.json'));IC=np.array(road['centerXZ']);IR=road['radiusM'];RC=np.array([cx,cz]);gr=-3.43;Z=gr+.095
asphalt=basic('1551 physically shaded roundabout asphalt',(.098,.112,.118),.87);paint=basic('1551 source supported road paint',(.74,.75,.72),.72);grass=basic('1551 mapped island grass',(.075,.18,.047),.87);curb=basic('1551 cast concrete curb',(.48,.49,.45),.82)
# Road texture micrograin, no flattened vehicle images.
for m,scale,dist in [(asphalt,22.,.014),(grass,5.,.05)]:
 n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');g0=n.new('ShaderNodeNewGeometry');tex=n.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=scale;tex.inputs['Detail'].default_value=3;l.new(g0.outputs['Position'],tex.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.22;bump.inputs['Distance'].default_value=dist;l.new(tex.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
 if m==grass:
  mix=n.new('ShaderNodeMixRGB');l.new(tex.outputs['Fac'],mix.inputs[0]);mix.inputs[1].default_value=(.045,.125,.029,1);mix.inputs[2].default_value=(.13,.25,.063,1);l.new(mix.outputs[0],b.inputs['Base Color'])
V=[];F=[];Mat=[]
def add(v,f,m):
 k=len(V);V.extend(v);F.extend([tuple(k+i for i in q)for q in f]);Mat.extend([m]*len(f))
N=360;ang=np.arange(N)*2*np.pi/N;u=np.stack([np.cos(ang),np.sin(ang)],1);d0=IC-RC;projection=u@d0;Rroad=53.4;t=-projection+np.sqrt(projection**2+Rroad**2-np.dot(d0,d0));outer=IC+t[:,None]*u;inner=IC+(IR+.14)*u
V0=np.r_[np.stack([inner[:,0],np.full(N,Z),inner[:,1]],1),np.stack([outer[:,0],np.full(N,Z),outer[:,1]],1)];add(V0.tolist(),[(i,(i+1)%N,(i+1)%N+N,i+N)for i in range(N)],0)
# Mapped grass island low curb and sloped green top. The exact seasonal
# flower installation remains unverified; no source vehicles baked.
v=np.stack([IC[0]+IR*u[:,0],np.full(N,Z+.22),IC[1]+IR*u[:,1]],1);add(np.r_[v,[[IC[0],Z+.30,IC[1]]]].tolist(),[(i,(i+1)%N,N)for i in range(N)],2)
va=[]
for q in u:
 for rad,h0 in [(IR-.08,Z+.18),(IR+.13,Z+.18),(IR+.13,Z+.035),(IR-.08,Z+.035)]:va.append([IC[0]+rad*q[0],h0,IC[1]+rad*q[1]])
add(va,[(4*i+j,4*((i+1)%N)+j,4*((i+1)%N)+(j+1)%4,4*i+(j+1)%4)for i in range(N)for j in range(4)],3)
for q in road['paintSegments']:
 a=np.array(q['startXZ']);b=np.array(q['endXZ']);d=b-a;n0=np.array([-d[1],d[0]])/max(np.linalg.norm(d),1e-6)*q['widthM']/2
 add([[p0[0],Z+.009,p0[1]]for p0 in [a+n0,b+n0,b-n0,a-n0]],[(0,1,2,3)],1)
v=np.asarray(V);me=bpy.data.meshes.new('1551 physical roundabout road and paint');me.from_pydata(np.stack([v[:,0],-v[:,2],v[:,1]],1).tolist(),[],F);me.update()
for m in [asphalt,paint,grass,curb]:me.materials.append(m)
me.polygons.foreach_set('material_index',np.array(Mat,'i4'));rr0=bpy.data.objects.new('1551 mapped island and corroborated road paint',me);s.collection.objects.link(rr0)
# Candidate gallery optical aperture ray check, start immediately below
# the glass and look down. No opaque continuous deck slab is allowed
# within 1m below pane centers; beams are outside pane centers.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();oc=[]
for t in (np.arange(72)+.5)*2*np.pi/72:
 C0=world([new[0]+r*math.cos(t),new[1]-.075,new[2]+r*math.sin(t)]);ok,hit,nn,idx,obj,_=s.ray_cast(dg,C0,Vector((0,0,-1)),distance=1.0);oc.append(obj.name if ok else 'clear')
audit={'testedPaneCenters':72,'clearBelowGlassWithin1m':oc.count('clear'),'firstHitCounts':{x:oc.count(x)for x in set(oc)},'limits':'Local clearance ray test only, not exact glass support or independent structural validation.'};(out/'glass-aperture-1551-public.json').write_text(json.dumps(audit,indent=2));print('1551 aperture audit',audit,flush=True)
# Actual 2026 train-source radiance approximated in an explicitly
# source-conditioned emissive material, not measured physical light.
q=json.load(open(j/'pearl-night-colors-1550/pearl-night-colors-1550-public.json'))['magentaPaletteSRGB']
def lin(c):
 c=np.array(c);return tuple(np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4).tolist())
night={0:'shaft',1:'silverBowl',2:'glazedBand',3:'glazedBand',4:'glazedBand',6:'glazedBand',8:'shaft',9:'shaft',10:'brightNode',12:'antennaTip',13:'antennaTip',14:'shaft',16:'brightNode'}
def mode(nightmode):
 b=s.world.node_tree.nodes.get('Background')
 if nightmode:
  b.inputs[0].default_value=(*lin(q['sky']['median']),1);b.inputs[1].default_value=.9;sunobj.hide_render=True
 else:b.inputs[0].default_value=(.66,.77,.92,1);b.inputs[1].default_value=.8;sunobj.hide_render=False
 for i,m in enumerate(mm):
  bs=m.node_tree.nodes.get('Principled BSDF');key=night.get(i)
  if nightmode and key:
   bs.inputs['Emission Color'].default_value=(*lin(q[key]['median']),1);bs.inputs['Emission Strength'].default_value=1.25 if i==10 else .91
  else:bs.inputs['Emission Strength'].default_value=0.
s.cycles.samples=14;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.055;s.render.resolution_x=768;s.render.resolution_y=576;s.render.resolution_percentage=100
rows=[]
cases=['glass-down-day','aerial-road-day','ring-night-calibrated']
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else cases
for key in cases:
 if key not in keys:continue
 mode(key=='ring-night-calibrated');ob.hide_render=key=='aerial-road-day'
 if key=='glass-down-day':
  a0=math.pi;C1=np.array([new[0]+r*math.cos(a0),new[1]+1.65,new[2]+r*math.sin(a0)]);fw=np.array([1.,-2.65,0.]);fw/=np.linalg.norm(fw);lens=36/(2*math.tan(math.radians(78)/2));sy=0.;roll=0.;s.render.resolution_x=768;s.render.resolution_y=576
 elif key=='aerial-road-day':
  C1=np.array(fit['cameraCandidateXYZ']);fw=np.array(fit['cameraForwardCandidate']);lens=36*fit['parameters'][5]*35/35.7;sy=fit['parameters'][6]/1000.;roll=fit['parameters'][4];s.render.resolution_x=768;s.render.resolution_y=512
 else:
  C1=np.array([cx-R0,Y+1.65,cz]);d0=np.array([new[0],135.,new[2]])-C1;fw=d0/np.linalg.norm(d0);lens=23.;sy=0.;roll=0.;s.render.resolution_x=768;s.render.resolution_y=768
 cam=s.camera;cam.location=world(C1);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.rotation_euler.rotate_axis('Z',roll);cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=lens;cam.data.shift_x=0;cam.data.shift_y=sy;cam.data.clip_end=20000;bpy.context.view_layer.update();f=out/(key+'.png');s.render.filepath=str(f);t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'actualRender':True,'cameraWorldM':C1.tolist(),'seconds':time.time()-t,'physicalPaintSegments':len(road['paintSegments']),'sourceRadiancePalette':key=='ring-night-calibrated','limits':'Physical candidate. Road markings source corroborated but not complete, nearby generic facades & landscaping incomplete. Night palette is source-conditioned emission approximation, not actual absolute lighting. Glass support only local optical test.'};rows.append(row);(out/'report-1551-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
