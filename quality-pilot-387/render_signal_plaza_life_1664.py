"""Source-supported curbside planter line, inferred adjoining apron,
denser leaves only inside prior multi-view crown volume, anonymous
licensed standing/seated people. One coherent compact physical scene.
Actual static visual prototype; no identifiable source person, exact
attendance, measured accessibility certification, or pedestrian motion."""
import bpy,numpy as np,json,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-plaza-life-actual-1664';O.mkdir(exist_ok=True);s=bpy.context.scene
src=(p/'render_signal_compact_context_1651.py').read_text();exec(compile(src[src.index('def world('):src.index('# World grade backing')],'compact-geometry-helpers','exec'))
D=J/'signal-flower-row-extended-1663';q=json.load(open(D/'curbside-row-fit-public.json'));centers=np.array(q['candidateCentersXZ']);origin=np.array(q['lineOriginXZ']);d=np.array(q['directionXZ']);n=np.array([-d[1],d[0]]);ts=(centers-origin)@d;tlo=ts.min()-1.15;thi=ts.max()+1.15
# Actual mapped roadway class extended too far across the photographed
# planter boundary. Split terrain only in the observed longitudinal
# interval and bounded plaza-side band; retain existing grade and UV.
terr=bpy.data.objects['1656 continuous graded mapped terrain'];old=terr.data;mats=list(old.materials);roadmi=next(i for i,m in enumerate(mats)if 'carriageway' in m.name)
apr=m0('1664 source-informed pale plaza apron, inferred fill',(.42,.42,.40),.82);N=apr.node_tree.nodes;L=apr.node_tree.links;bs=N.get('Principled BSDF');uvN=N.new('ShaderNodeUVMap');uvN.uv_map='1664 local plaza aligned ST';E=J/'signal-plaza-paving-bands-candidate'
def image_node(f,cs):
 t=N.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(E/f),check_existing=True);t.image.colorspace_settings.name=cs;t.extension='REPEAT';L.new(uvN.outputs[0],t.inputs[0]);return t
tx=image_node('plaza-slabs-basecolor.png','sRGB');ro=image_node('plaza-slabs-roughness.png','Non-Color');height=image_node('plaza-slabs-height.png','Non-Color');L.new(tx.outputs[0],bs.inputs['Base Color']);L.new(ro.outputs[0],bs.inputs['Roughness']);bu=N.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.55;bu.inputs['Distance'].default_value=.011;L.new(height.outputs[0],bu.inputs['Height']);L.new(bu.outputs[0],bs.inputs['Normal']);mats.append(apr);aprmi=len(mats)-1
def st(a):
 xz=np.array([a[0],-a[1]]);v=xz-origin;return np.array([v@d,v@n])
def cut(v,k,c,sg):
 out=[]
 if len(v)<3:return out
 for i,a in enumerate(v):
  b=v[(i+1)%len(v)];da=(st(a)[k]-c)*sg;db=(st(b)[k]-c)*sg;ia=da>=-1e-8;ib=db>=-1e-8
  if ia:out.append(a)
  if ia!=ib:out.append(a+(b-a)*(da/(da-db)))
 return out
rect=[(0,tlo,1),(0,thi,-1),(1,-14.,1),(1,.12,-1)]
V=[];F=[];M=[];split=0;area=0.
def fan(v,mi):
 global area
 if len(v)<3:return
 for k in range(1,len(v)-1):
  q0=np.array([v[0],v[k],v[k+1]]);a0=np.linalg.norm(np.cross(q0[1]-q0[0],q0[2]-q0[0]))/2
  if a0<1e-9:continue
  ix=len(V);V.extend(q0);F.append([ix,ix+1,ix+2]);M.append(mi)
  if mi==aprmi:area+=a0
for f in old.polygons:
 v=[np.array(old.vertices[i].co)for i in f.vertices];mi=f.material_index;P=np.array([st(z)for z in v])
 if mi==1 or P[:,0].max()<tlo or P[:,0].min()>thi or P[:,1].max()<-14 or P[:,1].min()>.12:fan(v,mi);continue
 rem=v;out=[]
 for k,c,sg in rect:
  ext=cut(rem,k,c,-sg)
  if len(ext)>=3:out.append(ext)
  rem=cut(rem,k,c,sg)
  if len(rem)<3:break
 if len(rem)>=3:
  split+=1
  for a0 in out:fan(a0,mi)
  fan(rem,aprmi)
 else:fan(v,mi)
me=bpy.data.meshes.new('1664 preserve terrain, split local road-apron class');me.from_pydata(V,[],F);me.update()
for m in mats:me.materials.append(m)
me.polygons.foreach_set('material_index',np.array(M,'i4'));uv=me.uv_layers.new(name='1661 metric street UV');uv.data.foreach_set('uv',np.array([(me.vertices[l.vertex_index].co.x/3,me.vertices[l.vertex_index].co.y/3)for l in me.loops],'f4').ravel());uv=me.uv_layers.new(name='1664 local plaza aligned ST');uv.data.foreach_set('uv',np.array([st(me.vertices[l.vertex_index].co)/4.8 for l in me.loops],'f4').ravel());terr.data=me
# Hide simulated vehicle instances intruding into the newly reclassified
# pedestrian apron and remove only scoped road markings on that side.
P=json.load(open(J/'signal-street-traffic-actual-1661/street-traffic-placements-private.json'));removedVehicles=[]
def in_apron(xz):
 z=xz-origin;return tlo<=z@d<=thi and -14<=z@n<=.12
for j,r in enumerate(P):
 c=np.array(r['centerXZ']);u=np.array(r['directionXZ']);v=np.array([-u[1],u[0]]);corners=[c]+[c+a*u+b*v for a in [-r['lengthM']/2,r['lengthM']/2]for b in [-r['widthM']/2,r['widthM']/2]]
 if any(in_apron(a)for a in corners):
  o=bpy.data.objects.get(f'1661 anonymous {r["kind"]} {j:02}')
  if o:o.hide_render=True;removedVehicles.append(j)
mark=bpy.data.objects['1661 source-map lane edges and dashed paint'];m0old=mark.data;vm=np.array([v.co[:]for v in m0old.vertices]);fm=np.array([f.vertices[:]for f in m0old.polygons]);mm=np.array([f.material_index for f in m0old.polygons]);bad=np.array([in_apron(np.array([v[0],-v[1]]))for v in vm[fm].mean(1)]);me=bpy.data.meshes.new('1664 supported street markings outside apron');me.from_pydata(vm.tolist(),[],fm[~bad].tolist());me.update()
for m in m0old.materials:me.materials.append(m)
me.polygons.foreach_set('material_index',mm[~bad].astype('i4'));mark.data=me
# Ground sampler on actual visible compact geometry.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
def support(q0,maxY=2.5):
 h,pt,no,i,b,_=s.ray_cast(dg,Vector((float(q0[0]),-float(q0[1]),maxY)),Vector((0,0,-1)),distance=20)
 if not h:return None,None,None
 return float(pt.z),b.name,b.data.polygons[i].material_index if b.type=='MESH'and 0<=i<len(b.data.polygons)else None
# Copy the distinct authored prior vessel modules as shared geometry
# with exact source-fitting line positions and inferred individual spacing.
oldPot=bpy.data.objects['1651 eight source-located flower vessels'];a=np.load(J/'signal-flower-planter-candidate/signal-flower-row-geometry-v1-private.npz');pv=a['V'];pf=a['F'];pm=a['M'];A=json.load(open(J/'signal-flower-planter-candidate/signal-flower-row-geometry-v1-public.json'));modules=A['moduleRows'];oldcent=np.array([r['shellCenterXZ']for r in modules]);od=oldcent[-1]-oldcent[0];od/=np.linalg.norm(od);on=np.array([-od[1],od[0]]);mid=pv[pf].mean(1)[:,[0,2]];which=np.argmin(np.linalg.norm(mid[:,None,:]-oldcent[None],axis=-1),axis=1);vertCols=[]
for i,r in enumerate(modules):
 keep=which==i;ff=pf[keep];idx=np.unique(ff);dic=np.full(len(pv),-1,'i4');dic[idx]=np.arange(len(idx));V0=pv[idx].copy();rel=V0[:,[0,2]]-oldcent[i];XZ=(rel@od)[:,None]*d+(rel@on)[:,None]*n;V0[:,0]=XZ[:,0];V0[:,2]=XZ[:,1];V0[:,1]-=r['groundFootYInferred'];me=bpy.data.meshes.new(f'1664 vessel module {i}');me.from_pydata([tuple(world(q))for q in V0],[],dic[ff].tolist());me.update()
 for m in oldPot.data.materials:me.materials.append(m)
 me.polygons.foreach_set('material_index',pm[keep].astype('i4'));col=bpy.data.collections.new(f'1664 reusable physical flower vessel {i}');o=bpy.data.objects.new(me.name,me);col.objects.link(o);vertCols.append(col)
pots=[];rejectedPots=0
for i,c in enumerate(centers):
 P0=[c]+[c+u*d+v*n for u in [-.50,.50]for v in [-.25,.25]];rs=[support(P)for P in P0];valid=[x[0]for x in rs if x[0]is not None and x[1]in (terr.name,'1637 continuous paving bands candidate','1658 unchanged measured local grade, joined material classes')]
 if len(valid)<5 or max(valid)-min(valid)>.22:rejectedPots+=1;continue
 Y=float(np.median(valid));o=bpy.data.objects.new(f'1664 source-line flower vessel {i}',None);o.instance_type='COLLECTION';o.instance_collection=vertCols[i%len(vertCols)];s.collection.objects.link(o);o.location=world([c[0],Y,c[1]]);pots.append({'centerXZ':c.tolist(),'actualSupportY':Y,'sourceFitBaseY':q['candidateBaseY'],'supportSpreadM':float(max(valid)-min(valid))})
# Densify only the measured 5+/6 crown support voxels. Each new leaf
# is physically authored; original actual branch/root placement retained.
TD=J/'signal-seating-groups-candidate';tree=bpy.data.objects['1650 five tree groups'];mats=list(tree.data.materials);base=json.load(open(TD/'five-young-tree-groups-geometry-v1-public.json'));rng=np.random.default_rng(1664);LV=[];LF=[];LM=[];leafRows=[]
for k in 'BCDEF':
 a=np.load(TD/f'{k}-crown-support-private.npz');P=a['P'];scores=a['scores'].sum(0);colors=np.median(a['colors'],axis=0)/255.;n0=base['groups'][k]['physicalLeafCount'];count=int(n0*2.15);prob=np.where(scores>=6,2.,1.);prob/=prob.sum();ix=rng.choice(len(P),min(count,len(P)),replace=False,p=prob)
 for j in ix:
  c=P[j].astype(float);u=rng.normal(size=3);u[1]*=.65;u/=np.linalg.norm(u);v=np.cross(u,rng.normal(size=3));v/=max(np.linalg.norm(v),1e-9);L=rng.uniform(.078,.128);W=L*rng.uniform(.48,.71);a0=c-u*L/2;b=c+u*L/2;l=c-u*.09*L+v*W/2;r=c-u*.09*L-v*W/2;nn=np.cross(u,v);mid=c+nn*.006
  q0=len(LV);LV.extend([a0,l,b,r,mid]);LF.extend([[q0,q0+1,q0+4],[q0+1,q0+2,q0+4],[q0+2,q0+3,q0+4],[q0+3,q0,q0+4]])
  color=colors[j];mi=(11 if k=='E'else 4)+int(np.clip((color[0]-color[1]+.07)*24,0,6));LM.extend([mi]*4)
 leafRows.append({'tree':k,'originalAuthoredLeafCount':n0,'additionalLeafCount':len(ix),'minimumSourceSupportViews':int(scores[ix].min())})
fol=mesh('1664 dense additional leaves within observed crowns',LV,LF,LM,mats)
for m in fol.data.materials:m.use_backface_culling=False
# Anonymous visitors using licensed HSRD scans and MIT seated poses.
# Existing source identities never reconstructed or used.
lib=str(p/'quality-pilot-959-composed-WIP.blend');known=json.load(open(p/'hsrd-481-template-report.json'));T=json.load(open(p/'assets/rocketbox-769/templates-771-public.json'));seats={r['collection']:r for r in T['templates']}
with bpy.data.libraries.load(lib,link=False)as (aa,bb):bb.collections=[n for n in aa.collections if (n.startswith('HSRD')or n.startswith('776 HSRD')or n in seats)]
cols={x.name:x for x in bb.collections if x};standing=[n for n in cols if 'HSRD' in n];sit=[n for n in cols if n in seats];assert len(standing)>=6 and len(sit)>=4
# refresh scene rays after pot/foliage insertion
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();people=[];occup=[];ground_names={'1637 continuous paving bands candidate','1658 unchanged measured local grade, joined material classes',terr.name}
def clear(q,r=.75):return not any(np.linalg.norm(q-z)<r for z in occup)
def ground(q,allowupper=False):
 y,nm,mi=support(q)
 if y is None:return None
 if allowupper and nm=='1656 upper path scoped to fitted landward edge':return y
 if not allowupper and nm in ground_names and (nm!=terr.name or mi==aprmi):return y
 return None
def person(q,kind,y,yaw,scale=1.,name=None):
 if not clear(q,.66):return False
 choices=standing if kind=='standing'else sit;n=name or choices[int(rng.integers(len(choices)))];o=bpy.data.objects.new(f'1664 anonymous {kind} visitor {len(people):03}',None);o.instance_type='COLLECTION';o.instance_collection=cols[n];s.collection.objects.link(o);o.location=world([q[0],y,q[1]]);o.rotation_euler.z=yaw;o.scale=(scale,)*3
 people.append({'kind':kind,'template':n,'locationXZ':q.tolist(),'heightY':float(y),'scale':float(scale)});occup.append(q.copy());return True
# Lower bench seating: exact source-located seat arm center and actual
# bench-top ray height, approximate avatar butt/foot relation.
B=json.load(open(TD/'four-located-seating-groups-geometry-v1-public.json'))['groupFitAndPlacement'];seatCheck=[]
for k,b in B.items():
 vv=np.array(b['sourceFit']['cornerXYZ']);along=vv[1,[0,2]]-vv[0,[0,2]];along/=np.linalg.norm(along);inside=vv[5,[0,2]]-vv[1,[0,2]];q0=vv[0,[0,2]];q1=vv[1,[0,2]];n0=np.array([-along[1],along[0]]);treeRoot=np.array(base['groups'][k[0]]['renderGroundRootXYZ'])[[0,2]]
 if np.dot(n0,(q0+q1)/2-treeRoot)<0:n0=-n0
 for f in [.22,.68]:
  c=q0+f*(q1-q0)+.5*inside;seatY,hit,mi=support(c);foot=c+n0*.42;fy=ground(foot)
  if seatY is None or 'seating groups' not in str(hit) or fy is None:continue
  height=seatY-fy;options=[nm for nm in sit if .83<height/seats[nm]['seatContactAboveFeetM']<1.14]
  if not options:continue
  nm=options[int(rng.integers(len(options)))];scale=height/seats[nm]['seatContactAboveFeetM'];loc=c-.20*n0
  if person(loc,'seated',fy,math.atan2(n0[0],n0[1]),scale,nm):seatCheck.append({'group':k,'actualSeatContactHeightM':height,'avatarScaledSeatHeightM':scale*seats[nm]['seatContactAboveFeetM']})
# Lower anonymous standing density around measured bench rows and pale
# apron, reject any actual ray that hits obstacle, road, rail or upper deck.
for trial in range(400):
 if sum(z['kind']=='standing' for z in people)>=19:break
 t0=rng.uniform(tlo,thi);u0=rng.uniform(-12,-2.0);q0=origin+d*t0+n*u0;Y=ground(q0)
 if Y is None or not clear(q0,.9):continue
 if any(ground(q0+np.array(v))is None for v in [(.26,0),(-.26,0),(0,.26),(0,-.26)]):continue
 if any(np.linalg.norm(q0-np.array(z['centerXZ']))<.9 for z in pots):continue
 person(q0,'standing',Y,float(rng.uniform(-math.pi,math.pi)),float(rng.uniform(.94,1.04)))
# Upper path anonymous density, leave an unobstructed center strip.
U=np.load(J/'west-full-ground-hires-1573/full-west-ground-mesh-private.npz');V=U['V'].reshape(len(U['stations']),len(U['lateral']),3);ss=U['stations']
def wp(st,lat):
 i=np.clip(np.searchsorted(U['lateral'],lat)-1,0,len(U['lateral'])-2);a=(lat-U['lateral'][i])/(U['lateral'][i+1]-U['lateral'][i]);return np.array([np.interp(st,ss,V[:,i,k]*(1-a)+V[:,i+1,k]*a)for k in range(3)])
upperN=0
for trial in range(500):
 if upperN>=45:break
 st=float(rng.uniform(190,275) if rng.random()<.7 else rng.uniform(155,315));lat=float(rng.choice([-4.2,-2.05,1.90])+rng.uniform(-.28,.28));q0=wp(st,lat)[[0,2]];Y=ground(q0,True)
 if Y is None or not clear(q0,.88):continue
 # Keep actual main centerline and edges clear; avoid no-hit notch.
 if any(abs((ground(q0+np.array(v),True)or 100)-Y)>.12 for v in [(.22,0),(-.22,0),(0,.22),(0,-.22)]):continue
 q1=wp(min(st+.5,315),lat)[[0,2]];u=q1-q0
 if person(q0,'standing',Y,math.atan2(u[0],u[1])+rng.choice([0.,math.pi])+rng.uniform(-.3,.3),rng.uniform(.94,1.05)):upperN+=1
# Give source-informed crowd/foliage static scene a test in actual camera
# and walk eye positions. Raw output retained; available external OIDN
# preview after render to avoid subsuming fine surfaces under noise.
rep={'apronMaterialAreaM2':area,'mappedTerrainFacesPartitioned':split,'vehiclesHiddenAtApron':len(removedVehicles),'roadMarkTrianglesRemoved':int(bad.sum()),'sourceLineSeparateGeometryMedianPx':q['medianSeparateImageLineErrorPx'],'planterInstances':len(pots),'rejectedPotSupport':rejectedPots,'potSupport':pots,'crownDensification':leafRows,'anonymousSeatedPeople':sum(r['kind']=='seated'for r in people),'anonymousStandingPeople':sum(r['kind']=='standing'for r in people),'upperVisitors':upperN,'seatContactChecks':seatCheck,'uniquePeopleTemplates':len(set(r['template']for r in people)),'visitorCredits':'Digital Reality Lab HSRD-100, CC BY 4.0; seated Microsoft Rocketbox, MIT, Copyright (c) Microsoft 2020','limits':'Source-observed row line and crowd density inform anonymous simulated scenery only; actual exact plants/people, traffic counts, occupancy, road and sidewalk bounds or safety not surveyed. New leaf cards inside 5+/6-view supported crown volume, individual positions inferred. Scene static; no exact real person reconstruction or motion claim.','views':[]}
(O/'plaza-life-public.json').write_text(json.dumps(rep,indent=2));(O/'anonymous-visitor-placements-private.json').write_text(json.dumps(people,indent=2))
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];qq=wp(245,0.);qq[1]+=.035;cases={'source65-life':(C[65],np.array([191.,-5.5,546.8]),850),'source62-life':(C[62],np.array([191.5,-4.1,518.]),720),'upper-eye-245':(qq+[0,1.65,0],qq+[-20,-1.,6],750)}
cam=s.camera;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';s.render.resolution_x=1080;s.render.resolution_y=720;s.cycles.samples=14;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.render.use_persistent_data=False;s.render.use_simplify=True;s.cycles.texture_limit_render='2048'
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases)
for k in keys:
 c,t,F=cases[k];cam.location=world(c);cam.rotation_euler=(world(t)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*F/1080;s.render.filepath=str(O/(k+'.png'));start=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'id':k,'seconds':time.time()-start});(O/'plaza-life-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-plaza-life-1664.blend'))
