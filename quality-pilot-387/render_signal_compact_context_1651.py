"""Memory-bounded physical west-bank cell with mapped street context, localized
lower grade, carved upper promenade notch and source-constrained fixtures.
No new certified route, no actual street-height or rail survey beyond
the prior limited measurements. Preserve source-dependent arrays privately."""
import bpy,numpy as np,json,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';E=J/'elevated-city-1506';O=J/'signal-compact-context-actual-1651';O.mkdir(exist_ok=True)
s=bpy.context.scene;center=np.array([182.,536.]);BAS=J/'signal-compact-cell-actual-1650/signal-compact-cell-1650.blend'
assert bpy.data.objects.get('1650 five tree groups')
def world(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
def m0(name,rgb,roughness,metallic=0):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=roughness;b.inputs['Metallic'].default_value=metallic;return m
def mesh(name,V,F,M,mats,U=None):
 V=np.asarray(V,'f4');F=np.asarray(F,'i4');M=np.asarray(M,'i4');xyz=np.stack([V[:,0],-V[:,2],V[:,1]],1).astype('f4');me=bpy.data.meshes.new(name)
 me.vertices.add(len(V));me.vertices.foreach_set('co',xyz.ravel());me.loops.add(F.size);me.loops.foreach_set('vertex_index',F.ravel());me.polygons.add(len(F));me.polygons.foreach_set('loop_start',np.arange(len(F),dtype='i4')*F.shape[1]);me.polygons.foreach_set('loop_total',np.full(len(F),F.shape[1],'i4'));me.update(calc_edges=False)
 for mt in mats:me.materials.append(mt)
 me.polygons.foreach_set('material_index',M); 
 if U is not None:
  uv=me.uv_layers.new(name='metric source UV');uv.data.foreach_set('uv',np.asarray(U,'f4').ravel())
 ob=bpy.data.objects.new(name,me);s.collection.objects.link(ob);return ob
def noise_bump(m,scale,strength,distance):
 n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');g=n.new('ShaderNodeNewGeometry');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=scale;noise.inputs['Detail'].default_value=3.;l.new(g.outputs['Position'],noise.inputs[0]);bu=n.new('ShaderNodeBump');bu.inputs['Strength'].default_value=strength;bu.inputs['Distance'].default_value=distance;l.new(noise.outputs['Fac'],bu.inputs['Height']);l.new(bu.outputs[0],b.inputs['Normal']);return noise
def subset(V,F,M,keep):
 ff=F[keep];ind=np.unique(ff);dd=np.full(len(V),-1,'i4');dd[ind]=np.arange(len(ind),dtype='i4');return V[ind].copy(),dd[ff],M[keep]
def inside_pad(P,poly,pad):
 poly=np.array(poly);lo=poly.min(0)-pad;hi=poly.max(0)+pad;sub=np.flatnonzero(((P>=lo)&(P<=hi)).all(1));out=np.zeros(len(P),'?')
 if not len(sub):return out
 q=P[sub];inside=np.zeros(len(q),'?');edge=np.zeros(len(q),'?')
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  v=b-a;d0=q-a;n2=np.dot(v,v)
  if n2<1e-12:continue
  u=np.clip((d0*v).sum(1)/n2,0,1);edge|=np.linalg.norm(d0-u[:,None]*v,axis=1)<=pad
  den=b[1]-a[1];inside^=((a[1]>q[:,1])!=(b[1]>q[:,1]))&(q[:,0]<a[0]+(b[0]-a[0])*(q[:,1]-a[1])/(den if abs(den)>1e-12 else 1e-12))
 out[sub]=inside|edge;return out
# World grade backing is lowered only near source-qualified plaza. This
# is a visually inferred backing, not a newly surveyed road grade.
def gradeweight(xz):
 d=np.linalg.norm(xz-center,axis=-1);w=np.clip((110-d)/45,0,1);return w*w*(3-2*w)
A=np.load(E/'elevated-terrain-1510-mesh.npz');V=A['V'];F=A['F'];M=A['M'];cen=V[F].mean(1);bounds=np.linalg.norm(cen[:,[0,2]]-center,axis=1)<1600
# Preserve large map polygons that intersect the cell even if their centroid is far.
bounds|=(np.linalg.norm(V[F][:,:,[0,2]]-center,axis=-1)<450).any(1)
v,f,m=subset(V,F,M,bounds);orig=v[:,1].copy();w=gradeweight(v[:,[0,2]]);v[:,1]=np.where(orig<-5.5,orig,orig*(1-w)+(-6.45)*w)
land=m0('1651 lower stone and city land, inferred grade',(.24,.24,.23),.86);noise_bump(land,35,.24,.013)
water=m0('1651 physical mapped Huangpu water',(.055,.083,.09),.18,.18);noise_bump(water,4,.45,.06)
grass=m0('1651 distant mapped green surface',(.085,.12,.048),.91);road=m0('1651 mapped carriageway micro-asphalt',(.062,.064,.064),.87);noise_bump(road,55,.2,.009);path=m0('1651 mapped footway stone backing',(.38,.37,.34),.81);noise_bump(path,25,.26,.012)
# Separate land materials as actual map classes. Prevent a merged mesh
# from sharing a vertex across distinct surfaces at different heights.
terr=mesh('1651 mapped city terrain with local inferred grade',v,f,m,[land,water,grass,road,path])
# Named building bodies use their own mapped/triangulated outlines, not proxies.
D=J/'west-signal-context-candidate';H=J/'west-asia-club-facades-candidate';T=J/'gutzlaff-signal-physical-candidate';K=json.load(open(D/'kaishi-geometry-v1-public.json'));B=json.load(open(D/'bright-geometry-v2-public.json'));S=json.load(open(T/'gutzlaff-signal-public.json'));Hj=json.load(open(H/'geometry-archival-public.json'))
B0=np.load(E/'elevated-buildings-1510-mesh.npz');V=B0['V'];F=B0['F'];M=B0['M'];P=V[F].mean(1)[:,[0,2]];keep=np.linalg.norm(P-center,axis=1)<1600
named=[('Kaishi',K['mapFootprintXZ']),('Bright',B['podiumFootprintXZMap']),('Signal Tower',S['mapFootprintXZ'])]
for q in Hj.get('bodies',[]):
 for key in ('mapFootprintXZ','footprintXZ','adjustedFootprintXZ'):
  if key in q:named.append((q.get('name','historic'),q[key]));break
# Exact map polygon IDs for the two heritage facade replacements.
import xml.etree.ElementTree as ET
root=ET.parse(J/'map/journey-corridor.osm').getroot();origin=json.load(open(J/'journey-map-plan-1493-public.json'))['originWGS84']
nds={n.get('id'):[(float(n.get('lon'))-origin['lon'])*origin['metersPerDegLon'],(origin['lat']-float(n.get('lat')))*origin['metersPerDegLat']]for n in root.findall('node')}
for w0 in root.findall('way'):
 if w0.get('id') in ('178410323','178410325'):
  pt0=[nds[x.get('ref')]for x in w0.findall('nd')if x.get('ref') in nds]
  if len(pt0)>=3:named.append(('Historic '+w0.get('id'),pt0))
drop={}
for name,poly in named:
 z=inside_pad(P,poly,.9)&keep;drop[name]=int(z.sum());keep&=~z
v,f,m=subset(V,F,M,keep);low=v[:,1]<-3.38;v[low,1]=v[low,1]*(1-gradeweight(v[low][:,[0,2]]))+(-6.44)*gradeweight(v[low][:,[0,2]])
# Local map proxy façades: simple scale-correct PBR window bands,
# deliberately distinct from precise historic replacements.
def mn(n,l,op,a,b=None):
 o=n.new('ShaderNodeMath');o.operation=op
 for i,x in enumerate((a,b)):
  if x is None:continue
  if isinstance(x,(float,int,np.number)):o.inputs[i].default_value=float(x)
  else:l.new(x,o.inputs[i])
 return o.outputs[0]
mats=[];pal=B0['roofPaletteSRGB']
for i,c in enumerate(pal):
 mt=m0('1651 mapped facade proxy %02d'%i,tuple(.15+.4*c),.77);n=mt.node_tree.nodes;l=mt.node_tree.links;bs=n.get('Principled BSDF');g=n.new('ShaderNodeNewGeometry');sp=n.new('ShaderNodeSeparateXYZ');ns=n.new('ShaderNodeSeparateXYZ');l.new(g.outputs['Position'],sp.inputs[0]);l.new(g.outputs['Normal'],ns.inputs[0])
 e=mn(n,l,'GREATER_THAN',mn(n,l,'ABSOLUTE',ns.outputs['X']),mn(n,l,'ABSOLUTE',ns.outputs['Y']))
 u=mn(n,l,'ADD',mn(n,l,'MULTIPLY',sp.outputs['Y'],e),mn(n,l,'MULTIPLY',sp.outputs['X'],mn(n,l,'SUBTRACT',1.,e)))
 def band(x,p,lo,hi):
  q=mn(n,l,'FRACT',mn(n,l,'DIVIDE',x,p));return mn(n,l,'MULTIPLY',mn(n,l,'GREATER_THAN',q,lo),mn(n,l,'LESS_THAN',q,hi))
 mask=mn(n,l,'MULTIPLY',mn(n,l,'MULTIPLY',band(u,2.9,.16,.8),band(sp.outputs['Z'],3.7,.20,.82)),mn(n,l,'LESS_THAN',mn(n,l,'ABSOLUTE',ns.outputs['Z']),.55))
 mx=n.new('ShaderNodeMixRGB');l.new(mask,mx.inputs[0]);mx.inputs[1].default_value=(*np.clip(.15+.40*c,0,1),1);mx.inputs[2].default_value=(.06,.082,.09,1);l.new(mx.outputs[0],bs.inputs['Base Color']);mats.append(mt)
city=mesh('1651 mapped city proxy context',v,f,m,mats)
# Load historical replacement geometry and independently gated source textures.
def detailed(dir0,stem,name):
 q=json.load(open(dir0/('geometry-archival-public.json' if dir0==H else stem+'-public.json')));a=np.load(dir0/(stem+'-private.npz'));mats=[]
 for m in q['materials']:
  mt=m0('1651 '+m['name'],m['rgb'],m['roughness'],m.get('metallic',0));n=mt.node_tree.nodes;l=mt.node_tree.links;bs=n.get('Principled BSDF');noise_bump(mt,28,.13,.01)
  atlas=m.get('archivalVisualDuskToneAtlas') or m.get('observedAtlas')
  if dir0==H and atlas and not(m.get('archivalVisualDuskToneAtlas') or atlas.startswith('178410323')):atlas=None
  if atlas:
   tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(dir0/atlas),check_existing=True);tx.extension='CLIP';uv=n.new('ShaderNodeTexCoord');l.new(uv.outputs['UV'],tx.inputs[0]);em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.88;mx=n.new('ShaderNodeMixShader');l.new(tx.outputs['Alpha'],mx.inputs[0]);l.new(bs.outputs[0],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],n.get('Material Output').inputs['Surface']);mt.cycles.emission_sampling='NONE'
  mats.append(mt)
 return mesh(name,a['V'],a['F'],a['M'],mats,a['UV'])
obK=detailed(D,'kaishi-geometry-v1','1651 Kaishi source-consistent physical facade')
obB=detailed(D,'bright-geometry-v2','1651 Bright source-consistent physical crown')
obH=detailed(H,'facade-geometry-archival','1651 Asia and Club licensed reference geometry')
a=np.load(T/'gutzlaff-signal-mesh.npz');tm=[]
for q in S['materialNames']:
 mt=m0('1651 Signal Tower '+q['name'],q['rgb'],q['roughness'],q.get('metallic',0));noise_bump(mt,25,.17,.014);tm.append(mt)
tower=mesh('1651 Signal Tower source-constrained',a['vertices'],a['triangles'],a['material_ids'],tm)
# Upper walk: actual profile and source-constrained notch, cropped by
# station to retain a coherent extended-neighborhood local cell.
D0=J/'west-full-ground-hires-1573';a=np.load(D0/'full-west-ground-mesh-private.npz');V0=a['V'];F0=a['F'];U0=a['uv'];station=a['stations'];lat=a['lateral'];sa=json.load(open(J/'signal-tower-landward-stair-prototype-1571/report.json'));ori=np.array(sa['frameOriginXYZ'])[[0,2]];L=np.array(sa['longitudinalDirectionXZ']);W=np.array(sa['landwardDirectionXZ']);q0=np.array(sa['openingLocalS_T']);poly=ori+q0[:,0,None]*L+q0[:,1,None]*W
if np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1))<0:poly=poly[::-1]
def cross(a,b):return float(a[0]*b[1]-a[1]*b[0])
def clip_side(v,a,b,inside):
 if len(v)<3:return []
 out=[];d=b-a
 for i,x in enumerate(v):
  y=v[(i+1)%len(v)];dx=cross(d,x[[0,2]]-a);dy=cross(d,y[[0,2]]-a);ix=dx>=-1e-8 if inside else dx<=1e-8;iy=dy>=-1e-8 if inside else dy<=1e-8
  if ix:out.append(x)
  if ix!=iy:out.append(x+(y-x)*(dx/(dx-dy)))
 return out
def subtract(v,bound):
 rem=list(v);out=[]
 for a,b in zip(bound,np.roll(bound,-1,axis=0)):
  if len(rem)<3:break
  ext=clip_side(rem,a,b,False);rem=clip_side(rem,a,b,True)
  if len(ext)>=3:out.append(ext)
 return out,rem
V0=V0.copy();V0[:,1]+=.035;vv=np.c_[V0,U0];kv=np.repeat(station,len(lat));keep=np.min(kv[F0],axis=1)>=155;keep&=np.max(kv[F0],axis=1)<=315
P0=[];F1=[];U1=[];cut=0
def addtri(t):
 j=len(P0);P0.extend([x[:3]for x in t]);U1.extend([x[3:5]for x in t]);F1.append([j,j+1,j+2])
for f0 in F0[keep]:
 tr=vv[f0];XZ=tr[:,[0,2]]
 if (XZ.max(0)<poly.min(0)).any()or(XZ.min(0)>poly.max(0)).any():addtri(tr);continue
 out,inside=subtract(tr,poly)
 if len(inside)<3:addtri(tr);continue
 cut+=1
 for ps in out:
  for i in range(1,len(ps)-1):
   if abs(cross(ps[i][[0,2]]-ps[0][[0,2]],ps[i+1][[0,2]]-ps[0][[0,2]]))>1e-7:addtri([ps[0],ps[i],ps[i+1]])
mt=m0('1651 upper promenade observed atlas and fine stone',(.38,.37,.35),.83);n=mt.node_tree.nodes;l=mt.node_tree.links;bs=n.get('Principled BSDF');uv=n.new('ShaderNodeTexCoord');tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(D0/'full-west-dusk-candidate-fill-private.png'),check_existing=True);tx.extension='CLIP';l.new(uv.outputs['UV'],tx.inputs[0]);noise_bump(mt,48,.3,.012)
em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.92;mx=n.new('ShaderNodeMixShader');l.new(tx.outputs['Alpha'],mx.inputs[0]);l.new(bs.outputs[0],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],n.get('Material Output').inputs[0]);mt.cycles.emission_sampling='NONE'
deck=mesh('1651 contiguous upper path and exact notch',P0,F1,np.zeros(len(F1),'i4'),[mt],np.array(U1).reshape(-1,3,2))
# Retaining edges and landward guard are visually inferred where not
# covered by source-constrained notch. Do not claim survey accuracy.
rows=V0.reshape(len(station),len(lat),3);ix=np.flatnonzero((station>=155)&(station<=315));stone=m0('1651 inferred retaining wall pale granite',(.38,.36,.33),.84);noise_bump(stone,25,.27,.025)
dark=m0('1651 inferred matte iron rail',(.032,.039,.04),.38,.67);steel=m0('1651 inferred six cable rails',(.11,.12,.13),.41,.65)
VP=[];FP=[];MP=[]
def add(v,f,m):
 j=len(VP);VP.extend(v);FP.extend([[j+i for i in q]for q in f]);MP.extend([m]*len(f))
def quad(a,b,c,d,m):add([a,b,c,d],[(0,1,2),(0,2,3)],m)
def tube(a,b,r,m,N=8):
 a=np.array(a);b=np.array(b);d=b-a;ll=np.linalg.norm(d)
 if ll<1e-6:return
 d/=ll;t=np.cross(d,[0,1,0])
 if np.linalg.norm(t)<.01:t=np.cross(d,[1,0,0])
 t/=np.linalg.norm(t);u=np.cross(d,t);v=[a+r*(np.cos(2*np.pi*k/N)*t+np.sin(2*np.pi*k/N)*u)for k in range(N)]+[b+r*(np.cos(2*np.pi*k/N)*t+np.sin(2*np.pi*k/N)*u)for k in range(N)];ff=[]
 for k in range(N):j=(k+1)%N;ff.extend([(k,j,j+N),(k,j+N,k+N)])
 add(v,ff,m)
def notched(a,b):
 pp=np.array([(a[[0,2]]+b[[0,2]])/2]);return bool(inside_pad(pp,poly,.8)[0])
for side in [0,-1]:
 for i,j in zip(ix[:-1],ix[1:]):
  a=rows[i,side].copy();b=rows[j,side].copy()
  if side==-1 and notched(a,b):continue
  bot=-6.48 if side==-1 else -5.56;quad(a,b,[b[0],bot,b[2]],[a[0],bot,a[2]],0)
 # source photo shows black landward curved rail, inferred repeat
 # dimensions along non-notched span. River edge still approximate.
 for j in range(int(math.ceil(station[ix[0]]/2.0)),int(station[ix[-1]]/2.0)):
  q=j*2.;r=(j+1)*2.;a=np.array([np.interp(q,station,rows[:,side,k])for k in range(3)]);b=np.array([np.interp(r,station,rows[:,side,k])for k in range(3)])
  if side==-1 and notched(a,b):continue
  ca=np.array([np.interp(q,station,rows[:,16,k])for k in range(3)]);cb=np.array([np.interp(r,station,rows[:,16,k])for k in range(3)]);na=ca-a;nb=cb-b;na[1]=nb[1]=0;na/=max(1e-6,np.linalg.norm(na));nb/=max(1e-6,np.linalg.norm(nb))
  ta=a+[0,1.08,0]+.21*na;tb=b+[0,1.08,0]+.21*nb
  tube(a,ta,.044,1);tube(ta,tb,.042,1)
  for h in [.16,.31,.46,.61,.76]:
   aa=a+[0,h,0]+.21*h/1.08*na;bb=b+[0,h,0]+.21*h/1.08*nb;tube(aa,bb,.008,2,6)
ret=mesh('1651 retaining edges and inferred non-notch guard',VP,FP,MP,[stone,dark,steel])
# Source-fit notch rails exactly as previous validated authored asset.
SD=J/'signal-tower-landward-stair-prototype-1571';names=['stone','darkMetal','cable','grout','paving','inferredStone','inferredLower'];palette=[(.59,.58,.55),(.042,.048,.05),(.19,.2,.21),(.25,.24,.24),(.53,.52,.5),(.56,.55,.52),(.43,.43,.41)];mats=[m0('1651 notch '+x,c,.62,.4 if i in (1,2)else 0.)for i,(x,c)in enumerate(zip(names,palette))]
vs=[];fs=[];mids=[];mi=0
for ln in (SD/'source-constrained-guard.obj').read_text().splitlines():
 z=ln.split()
 if not z:continue
 if z[0]=='v':vs.append([float(x)for x in z[1:4]])
 if z[0]=='usemtl':mi=names.index(z[1])
 if z[0]=='f':
  f=[int(i.split('/')[0])-1 for i in z[1:]]
  for k in range(1,len(f)-1):fs.append([f[0],f[k],f[k+1]]);mids.append(mi)
guard=mesh('1651 source-constrained stair guard',vs,fs,mids,mats)
# Local unique flower vessels and tree A restored; no duplicated groups.
src=(p/'render_signal_local_grade_1622.py').read_text();exec(compile(src[src.index('def load_fixture('):src.index('g,ng=load_fixture')],'source-fixture','exec'))
D4=J/'signal-lower-planter-candidate';D6=J/'signal-flower-planter-candidate';D7=J/'signal-tree-crown-candidate'
planters,np0=load_fixture(D6,'signal-flower-row-geometry-v1','1651 eight source-located flower vessels')
treeA,na=load_fixture(D7,'young-tree-crown-geometry-v1','1651 distinct previously located tree A')
trunk,nb=load_fixture(D4,'tree-support-geometry-v1','1651 tree A tripod')
bench,nc=load_fixture(D4,'bench-geometry-v1','1651 distinct first bench')
# Preserve exact real planters and validate floor under the upper walk center.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();samples=[]
for sta in np.linspace(170,300,131):
 q=np.array([np.interp(sta,station,rows[:,16,k])for k in range(3)]);h,pt,no,i,b,_=s.ray_cast(dg,world(q+[0,2,0]),Vector((0,0,-1)),distance=2.5);samples.append({'stationM':float(sta),'firstHit':b.name if h else None,'deltaM':float(pt.z-q[1])if h else None})
# source camera plus actual translated eye-height views; no claim of surveyed walkability.
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cases={'source65-context':(C[65],np.array([191.,-5.5,546.8]),850),'source62-context':(C[62],np.array([191.5,-4.1,518.]),720)}
for sta in (235,245,255):
 q=np.array([np.interp(sta,station,rows[:,16,k])for k in range(3)]);cases[f'upper-eye-{sta}']=(q+[0,1.65,0],q+[-20,-1.,6],750)
s.world.node_tree.nodes.get('Background').inputs[0].default_value=(.48,.58,.76,1);s.world.node_tree.nodes.get('Background').inputs[1].default_value=.40
for ob in s.objects:
 if ob.type=='LIGHT':ob.data.energy=.35;ob.data.color=(1.,.88,.70)
s.view_settings.view_transform='Standard';s.render.resolution_x=1080;s.render.resolution_y=720;s.cycles.samples=24;s.cycles.adaptive_threshold=.07;s.cycles.use_denoising=False;s.cycles.texture_limit_render='2048';s.render.use_simplify=True;s.render.use_persistent_data=False
cam=s.camera;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=2500;cam.data.clip_start=.08;cam.data.shift_x=cam.data.shift_y=0.
rep={'mappedTerrainTriangles':len(terr.data.polygons),'mappedCityTriangles':len(city.data.polygons),'namedProxyFacesRemoved':drop,'historicAndTowerTriangles':sum(len(o.data.polygons)for o in [obK,obB,obH,tower]),'upperPromenadeTriangles':len(deck.data.polygons),'notchTriangleCuts':cut,'inferredRetainingRailTriangles':len(ret.data.polygons),'sourceGuardTriangles':len(guard.data.polygons),'additionalFixturesTriangles':np0+na+nb+nc,'upperCenterFloorRays':samples,'views':[],'limits':'Actual isolated geographically located physical west cell. Inferred local backing grade, mapped proxies, retaining edges and non-notch rails are not survey. Source atlas dated dusk; no independent photometric validation and no lower public route claim. Decorative lighting and traffic incomplete.'}
(O/'physical-context-public.json').write_text(json.dumps(rep,indent=2))
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['source65-context','source62-context','upper-eye-245']
for k in keys:
 c,t,ff=cases[k];cam.location=world(c);cam.rotation_euler=(world(t)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*ff/1080;s.render.filepath=str(O/(k+'.png'));st=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'id':k,'camera':c.tolist(),'target':t.tolist(),'seconds':time.time()-st});(O/'physical-context-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-context-1651.blend'))
