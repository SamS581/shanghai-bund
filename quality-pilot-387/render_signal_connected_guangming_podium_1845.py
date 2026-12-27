"""Physically connected Guangming lower podium using four measured approximate cornice points,
source-constrained window bays, and rear mapped continuity. Compare native local reserves.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-guangming-podium-support-1841';O=J/'signal-guangming-connected-podium-1845';O.mkdir(exist_ok=True);fit=json.load(open(J/'signal-guangming-podium-fit-1844/podium-support-fit-public.json'));K=np.array(fit['shaftCapXZ']);W=np.array(fit['candidateSupportXZ']);P=np.array(json.load(open(A/'podium-current-overlay-public.json'))['oldPodiumXZ']);CAMS={q['row']:q for q in json.load(open(A/'podium-support-cameras-public.json'))['views']}
s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];bpy.context.view_layer.update()
def w(v):return Vector((v[0],-v[2],v[1]))
def xyz(xz,y):return np.array([xz[0],y,xz[1]])
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=28;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
crop=[320,245,790,710];res=[62,69,70];rep={'limits':'Source-constrained local podium support, four approximate manual multi-view cornice corners; east inset/underside fit, north/chamfer approximate, rear retained from mapped footprint. Window bay bounds inferred from training projections. Building not surveyed; no changes to path or upper shaft.','reserves':res,'cropXYXY':crop,'actualViews':[]}
def look(i):
 q=CAMS[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();width,height=q['W'],q['H'];c.data.lens=36*q['F']/width;s.render.resolution_x=width;s.render.resolution_y=height;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/width;s.render.border_max_x=x1/width;s.render.border_min_y=(height-y1)/height;s.render.border_max_y=(height-y0)/height
def eye(xz,heading,up=.65):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok,xz
 q=np.array([xz[0],float((deck.matrix_world@p).z)+1.65,xz[1]]);target=q+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(q);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;return q.tolist()
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':name,'seconds':time.time()-t});(O/'connected-podium-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:look(i);render(f'{i}-baseline')
# Retain exact old objects as hidden reversible evidence. Only lower mass/relief and cornice are replaced.
for nm,fc in [('1651 Bright source-consistent physical crown',138),('1772 Guangming physical visible podium relief',3503),('1791 connected crown and podium cap',12)]:
 ob=bpy.data.objects[nm];assert len(ob.data.polygons)==fc,(nm,len(ob.data.polygons));ob.hide_render=True;ob.hide_set(True)
# Clockwise connected outline: mapped rear and measured shaft-adjacent wall support.
outline=np.array([P[0],P[1],W[4],W[3],W[2],W[1],P[3],P[4]])
rep['connectedPodiumXZ']=outline.tolist();rep['measuredUnderY']=fit['undersideY'];rep['measuredEastInsetM']=fit['eastMeasuredInwardM']
def mat(n,c,rough,metal=0):
 m=bpy.data.materials.new('1845 '+n);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m,b
stone,bs=mat('weathered pale limestone facade',(.44,.385,.315),.73);N=stone.node_tree.nodes;L=stone.node_tree.links
g=N.new('ShaderNodeNewGeometry');noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=6.2;noise.inputs['Detail'].default_value=4;noise.inputs['Roughness'].default_value=.76;L.new(g.outputs['Position'],noise.inputs['Vector'])
r=N.new('ShaderNodeValToRGB');r.color_ramp.elements[0].position=.15;r.color_ramp.elements[0].color=(.34,.289,.232,1);r.color_ramp.elements[1].position=.85;r.color_ramp.elements[1].color=(.50,.443,.36,1);L.new(noise.outputs['Fac'],r.inputs[0]);L.new(r.outputs[0],bs.inputs['Base Color'])
fine=N.new('ShaderNodeTexNoise');fine.inputs['Scale'].default_value=171;fine.inputs['Detail'].default_value=2;L.new(g.outputs['Position'],fine.inputs['Vector']);bm=N.new('ShaderNodeBump');bm.inputs['Strength'].default_value=.14;bm.inputs['Distance'].default_value=.007;L.new(fine.outputs['Fac'],bm.inputs['Height']);L.new(bm.outputs[0],bs.inputs['Normal'])
trim,_=mat('warm carved cornice limestone',(.49,.422,.347),.66);joint,_=mat('recessed stone shadow mortar',(.22,.18,.15),.88)
glass,b=mat('muted green deep glazing',(.027,.057,.046),.24,.22);b.inputs['Specular IOR Level'].default_value=.40
frame,_=mat('dark bronze slender mullions',(.045,.041,.029),.38,.50)
dark,_=mat('dark recessed grille',(.035,.032,.028),.82)
glasslight,b=mat('subtle warm occupied window',(.035,.063,.045),.29,.19);b.inputs['Emission Color'].default_value=(.30,.17,.058,1);b.inputs['Emission Strength'].default_value=.18
mats=[stone,trim,joint,glass,frame,dark,glasslight]
V=[];F=[];M=[]
def face(points,mi,outward=None):
 a=np.asarray(points);idx=len(V);V.extend(a.tolist());f=list(range(idx,idx+len(a)))
 if outward is not None and np.dot(np.cross(a[1]-a[0],a[2]-a[0]),outward)<0:f=f[::-1]
 F.append(f);M.append(mi)
def box(o,du,dv,dz,mi):
 o,du,dv,dz=map(np.asarray,(o,du,dv,dz));vv=np.array([o+du*i+dv*j+dz*k for k in (0,1)for j in (0,1)for i in (0,1)]);ce=vv.mean(0);off=len(V);V.extend(vv.tolist())
 for q in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]:
  q=list(q);z=vv[q]
  if np.cross(z[1]-z[0],z[2]-z[0])@(z.mean(0)-ce)<0:q=q[::-1]
  F.append([off+i for i in q]);M.append(mi)
# Solid connected body (clockwise footprint); exterior sides, top and bottom.
for i,a in enumerate(outline):
 b=outline[(i+1)%len(outline)];e=b-a;n=np.array([-e[1],e[0]]);n/=np.linalg.norm(n);face([xyz(a,-5.56),xyz(b,-5.56),xyz(b,23.31),xyz(a,23.31)],0,xyz(n,0))
face([xyz(a,23.31)for a in outline],0,[0,1,0]);face([xyz(a,-5.56)for a in outline],0,[0,-1,0])
# Actual visible front façade bands, source-supported bay intervals, some unknown ends inferred.
bay={1:[(1.35,5.40,10.72,20.30),(8.48,11.90,10.70,20.18),(14.20,19.28,10.70,20.28)],2:[(.75,7.20,10.73,20.72)],3:[(1.10,6.15,10.70,20.30),(9.50,15.62,11.05,20.15),(20.10,23.05,7.30,20.0)]}
rep['bayIntervalsM_Y']=bay
for i,bspec in bay.items():
 a,b=W[i],W[(i+1)%6];e=b-a;length=np.linalg.norm(e);e/=length;n=np.array([e[1],-e[0]])
 def strip(x,y,l,h,dep,mi,off=.018):
  if l<=0 or h<=0:return
  box(xyz(a+e*x+n*off,y),xyz(e*l,0),xyz(n*dep,0),[0,h,0],mi)
 # Continuous rusticated stone joints interrupt where glazing sits on top.
 for y in np.arange(-4.4,23.0,1.15):strip(.01,y,length-.02,.025,.016,2,.019)
 for y,h,dep in [(-4.15,.20,.12),(5.15,.18,.10),(8.75,.22,.16),(10.25,.23,.24),(20.98,.16,.22),(22.87,.15,.26)]:
  strip(.02,y,length-.04,h,dep,1,.022)
 for j,(x0,x1,y0,y1) in enumerate(bspec):
  wd=x1-x0
  strip(x0-.10,y0-.10,wd+.20,y1-y0+.20,.045,2,.036)
  strip(x0,y0,wd,y1-y0,.047,3,.075)
  # Drip and jamb fillet, narrower than the structural stone piers.
  for x in (x0-.12,x1):strip(x,y0-.08,.12,y1-y0+.16,.15,1,.07)
  strip(x0-.12,y0-.14,wd+.24,.14,.19,1,.06);strip(x0-.12,y1,wd+.24,.13,.16,1,.06)
  panels=max(2,round(wd/1.15))
  for k in range(1,panels):strip(x0+wd*k/panels,y0,.075,y1-y0,.055,4,.112)
  for y in np.arange(y0+1.65,y1-.10,1.65):strip(x0,y,wd,.07,.055,4,.11)
  # Small transom openings above tall glass, actual visible rectangular openings.
  sw=min(.9,wd*.26);sx=(x0+x1-sw)/2;strip(sx,21.45,sw,1.10,.05,3,.05);strip(sx-.08,21.39,sw+.16,.07,.14,1,.05)
  # Lower rounded opening (source approx top y4.8). Width follows training source chamfer arch.
  mid=(x0+x1)/2;radius=min(1.20,wd*.30);spring=4.88-radius;bottom=-3.35
  poly=[xyz(a+e*(mid-radius)+n*.062,bottom),xyz(a+e*(mid+radius)+n*.062,bottom),xyz(a+e*(mid+radius)+n*.062,spring)]
  for ang in np.linspace(0,np.pi,16)[1:]:poly.append(xyz(a+e*(mid+np.cos(ang)*radius)+n*.062,spring+np.sin(ang)*radius))
  face(poly,3,xyz(n,0))
  for yy in np.arange(bottom+1.2,spring,1.25):strip(mid-radius,yy,radius*2,.055,.055,4,.085)
  strip(mid-radius,bottom,.08,spring-bottom,.08,4,.08);strip(mid+radius-.08,bottom,.08,spring-bottom,.08,4,.08)
  # Broad pale stone piers between glass panels, thin projecting vertical stone edges.
  strip(max(.02,x0-.33),10.40,.26,10.35,.14,0,.026)
  strip(min(length-.25,x1+.08),10.40,.24,10.35,.14,0,.026)
 # For the wide corner glass, subtle decorative dark triangular vent under the projecting sill.
 if i==2:
  x0,x1=2.0,6.1
  face([xyz(a+e*x0+n*.09,9.8),xyz(a+e*x1+n*.09,9.8),xyz(a+e*(x1-1.2)+n*.09,8.3),xyz(a+e*(x0+.6)+n*.09,8.3)],5,xyz(n,0))
  for y in np.arange(8.45,9.7,.18):strip(x0+.4,y,x1-x0-1,.035,.03,4,.10)
# Continuous sculpted cornice around the shaft-supported body, not a dangling vertical ring.
# Measured underside y23.30, upper y24.64. Fit bevel up to exact upper shaft lower contour.
rings=[(W,23.15),((.65*W+.35*K),23.30),(K,23.52),(K,23.72),((.15*W+.85*K),23.80),(K,23.98),(K,24.52),(K,24.65),((.8*K+.2*W),25.07)]
for j in range(len(rings)-1):
 Q,y=rings[j];R,y2=rings[j+1]
 for i in range(6):
  k=(i+1)%6;e=K[k]-K[i];n=np.array([e[1],-e[0]])/np.linalg.norm(e);face([xyz(Q[i],y),xyz(Q[k],y),xyz(R[k],y2),xyz(R[i],y2)],1 if j not in [2,4]else 2,xyz(n,0))
# Extra supporting body above old podium top to lower cap, closed roof beneath existing physical shaft.
face([xyz(a,23.15)for a in W],1,[0,-1,0])
me=bpy.data.meshes.new('1845 connected measured-inset Guangming podium');me.from_pydata([tuple(w(a))for a in V],[],F);me.update()
for m in mats:me.materials.append(m)
for p,i in zip(me.polygons,M):p.material_index=i
ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);rep['meshFaces']=len(F);rep['meshVertices']=len(V)
for i in res:look(i);render(f'{i}-candidate')
eye([242.58,581.85],[-1,.32]);s.cycles.samples=48;s.cycles.adaptive_threshold=.09;render('eye-west')
eye([249.,588.5],[-1,.20]);render('eye-translated-west')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-connected-podium-1845.blend'))
