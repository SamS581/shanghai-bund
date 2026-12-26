"""Local compact west-bank corrective candidate. Source-constrained
landward rail fit replaces a too-wide atlas chart edge. Smoothly
subdivided mapped backing protects the lower measured plaza, without
asserting surveyed road grade or public access. New near facade
replacements use only independently favorable texture faces."""
import bpy,numpy as np,json,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-compact-rail-context-actual-1656';O.mkdir(exist_ok=True);s=bpy.context.scene
# Reuse non-rendering helper functions from actual compact context.
src=(p/'render_signal_compact_context_1651.py').read_text()
exec(compile(src[src.index('def world('):src.index('# World grade backing')],'1651 helpers','exec'))
g=np.load(J/'west-full-ground-hires-1573/full-west-ground-mesh-private.npz');sta=g['stations'];lat=g['lateral'];V0=g['V'].reshape(len(sta),len(lat),3);Cpath=V0[:,16,:];Cpath=Cpath.copy();Cpath[:,1]+=.035
A=json.load(open(J/'signal-landward-rail-fit-1655/rail-constrained-fit-public.json'));rows=A['sections'];ss=np.array([r['stationM']for r in rows]);fl=np.array([r['footLateralM']for r in rows]);foot=np.array([r['footXYZ']for r in rows]);top=np.array([r['topXYZ']for r in rows])
def width(st):
 return float(np.interp(st,np.r_[233.,ss,266.],np.r_[8.,fl,8.])) if 233<=st<=266 else 8.
# Keep all original source UVs; cut only the landward chart excess.
deck=bpy.data.objects['1651 contiguous upper path and exact notch'];old=deck.data;mat=list(old.materials);uv=old.uv_layers.active;V=[];F=[];U=[];removed=0
def cut(v):
 out=[]
 for i,a in enumerate(v):
  b=v[(i+1)%len(v)];da=width((1-a[4])*sta[-1])-(a[3]*16-8);db=width((1-b[4])*sta[-1])-(b[3]*16-8);ia=da>=-1e-6;ib=db>=-1e-6
  if ia:out.append(a)
  if ia!=ib:out.append(a+(b-a)*(da/(da-db)))
 return out
for f0 in old.polygons:
 v=[np.r_[np.array(old.vertices[old.loops[i].vertex_index].co),np.array(uv.data[i].uv)]for i in f0.loop_indices];out=cut(v)
 if len(out)!=len(v) or any(not np.allclose(a,b)for a,b in zip(v,out)):removed+=1
 for k in range(1,len(out)-1):
  q=np.array([out[0],out[k],out[k+1]])
  if np.linalg.norm(np.cross(q[1,:3]-q[0,:3],q[2,:3]-q[0,:3]))<1e-9:continue
  j=len(V);V.extend(q[:,:3]);U.extend(q[:,3:]);F.append([j,j+1,j+2])
me=bpy.data.meshes.new('1656 source-fitted landward edge truncation');me.from_pydata(V,[],F);me.update()
for mt in mat:me.materials.append(mt)
uv=me.uv_layers.new(name='upper metric source UV');uv.data.foreach_set('uv',np.array(U,'f4').ravel());deck.data=me;deck.name='1656 upper path scoped to fitted landward edge'
# Remove only landward retaining/rail faces within transition interval.
ob=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];old=ob.data;mat=list(old.materials);vv=np.array([v.co[:]for v in old.vertices]);ff=np.array([f.vertices[:]for f in old.polygons]);mm=np.array([f.material_index for f in old.polygons]);mid=vv[ff].mean(1);xz=mid[:,[0,1]].copy();xz[:,1]*=-1
# Project the world centroid to nearby centerline station.
ix=np.argmin(np.sum((xz[:,None,:]-Cpath[None,:,[0,2]])**2,axis=-1),axis=1);u=V0[ix,-1][:,[0,2]]-Cpath[ix][:,[0,2]];u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-8);lateral0=np.sum((xz-Cpath[ix][:,[0,2]])*u,axis=1)
bad=(sta[ix]>=232.8)&(sta[ix]<=266.2)&(lateral0>0);good=~bad
me=bpy.data.meshes.new('1656 old retaining and rail outside scoped interval');me.from_pydata(vv.tolist(),[],ff[good].tolist());me.update()
for mt in mat:me.materials.append(mt)
me.polygons.foreach_set('material_index',mm[good].astype('i4'));ob.data=me
# Fitted rail posts measured from source ray/ground intersections:
# robust uninterrupted center spacing around 1.43m. Physical profile
# and exact endpoint transitions inferred; fit top height hit lower bound.
stone=mat[0];dark=mat[1];steel=mat[2];VP=[];FP=[];MP=[]
def add(v,f,m):
 j=len(VP);VP.extend(v);FP.extend([[j+i for i in q]for q in f]);MP.extend([m]*len(f))
def quad(a,b,c,d,m):add([a,b,c,d],[(0,1,2),(0,2,3)],m)
def beam(a,b,w,h,m):
 a,b=np.array(a),np.array(b);d=b-a
 if np.linalg.norm(d)<1e-6:return
 d/=np.linalg.norm(d);u=np.cross(d,[0,1,0])
 if np.linalg.norm(u)<.01:u=np.cross(d,[1,0,0])
 u/=np.linalg.norm(u);v=np.cross(d,u);Q=[pt+su*w/2*u+sv*h/2*v for pt in (a,b)for su,sv in [(-1,-1),(1,-1),(1,1),(-1,1)]];F0=[]
 for j,k in [(0,1),(1,2),(2,3),(3,0)]:F0.extend([(j,k,k+4),(j,k+4,j+4)])
 F0.extend([(0,2,1),(0,3,2),(4,5,6),(4,6,7)]);add(Q,F0,m)
def loc(st):
 cc=np.array([np.interp(st,sta,Cpath[:,i])for i in range(3)]);u=np.array([np.interp(st,sta,V0[:,-1,i])for i in range(3)])-cc;u[1]=0;u/=np.linalg.norm(u)
 base=cc+u*width(st)+[0,.12,0]
 if ss[0]<=st<=ss[-1]:
  b=np.array([np.interp(st,ss,foot[:,i])for i in range(3)]);t=np.array([np.interp(st,ss,top[:,i])for i in range(3)]);return b,t,u
 return base,base+[0,.88,0]-.19*u,u
cuts=np.arange(233,266.01,.25)
for i,j in zip(cuts[:-1],cuts[1:]):
 a,t,u=loc(i);b,t2,u2=loc(j);aa=a-[0,.12,0];bb=b-[0,.12,0]
 quad(aa,bb,[bb[0],-6.44,bb[2]],[aa[0],-6.44,aa[2]],0);beam(a-[0,.06,0],b-[0,.06,0],.30,.12,0);beam(t,t2,.082,.048,1)
 for q in [.14,.27,.40,.53,.66]:beam(a+(t-a)*q/.75,b+(t2-b)*q/.75,.014,.014,2)
for st in np.arange(233.1,266.,1.43):
 a,t,u=loc(st);beam(a,t,.098,.065,1)
rail=mesh('1656 fitted landward rail, curb and retaining edge',VP,FP,MP,[stone,dark,steel])
# Rebuild map backing from the original mapped triangle topology.
# Subdivide precisely at a local grid. Height field is continuous at
# every grid boundary and at the outer scope. Actual map class remains.
E=J/'elevated-city-1506';D=np.load(E/'elevated-terrain-1510-mesh.npz');V=D['V'];F=D['F'];M=D['M'];Q=V[F].mean(1);cn=np.array([182.,536.]);keep=np.linalg.norm(Q[:,[0,2]]-cn,axis=1)<1600;keep|=(np.linalg.norm(V[F][:,:,[0,2]]-cn,axis=-1)<450).any(1)
oldterrain=bpy.data.objects['1652 locally split mapped terrain'];mats=list(oldterrain.data.materials)
# Add pale physical pavers only to inferred nearby landward apron.
apron=m0('1656 inferred local pale plaza backing',(.39,.39,.37),.83);noise_bump(apron,35,.22,.014);n=apron.node_tree.nodes;l=n.links if hasattr(n,'links')else apron.node_tree.links;bs=n.get('Principled BSDF');geo=n.new('ShaderNodeNewGeometry');sc=n.new('ShaderNodeVectorMath');sc.operation='SCALE';apron.node_tree.links.new(geo.outputs['Position'],sc.inputs[0]);sc.inputs['Scale'].default_value=1/4.8;tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.get('plaza-slabs-basecolor.png')or bpy.data.images.load(str(J/'signal-plaza-paving-bands-candidate/plaza-slabs-basecolor.png'));tx.extension='REPEAT';apron.node_tree.links.new(sc.outputs[0],tx.inputs['Vector']);apron.node_tree.links.new(tx.outputs['Color'],bs.inputs['Base Color']);mats.append(apron)
def smooth(t):return t*t*(3-2*t)
def yfield(v,mid):
 if mid==1:return v[1]
 q=v[[0,2]];b=np.linalg.norm(q-cn);w=smooth(np.clip((145-b)/80,0,1));base=v[1]*(1-w)+(-5.59)*w
 d0=np.maximum(np.maximum(np.array([169.,514.])-q,q-np.array([204.,555.])),0);dist=np.linalg.norm(d0);w2=smooth(np.clip((22-dist)/18,0,1));target=[-6.47,-5.56,-6.46,-6.43,-6.42][mid];return base*(1-w2)+target*w2
# Convex clipping using source XZ boundaries.
def clip(v,axis,c,sign):
 out=[]
 if len(v)<3:return out
 for i,a in enumerate(v):
  b=v[(i+1)%len(v)];da=(a[axis]-c)*sign;db=(b[axis]-c)*sign;ia=da>=-1e-8;ib=db>=-1e-8
  if ia:out.append(a)
  if ia!=ib:out.append(a+(b-a)*(da/(da-db)))
 return out
rect=[(0,32,1),(0,332,-1),(2,386,1),(2,686,-1)];VV=[];FF=[];MM=[];insideCount=0
def addpoly(v,mid,subdivide=False):
 global insideCount
 if len(v)<3:return
 for k in range(1,len(v)-1):
  a=np.array([v[0],v[k],v[k+1]]); 
  if np.linalg.norm(np.cross(a[1]-a[0],a[2]-a[0]))<1e-8:continue
  if subdivide:insideCount+=1
  for i in range(3):a[i,1]=yfield(a[i],mid)
  pt=a.mean(0);mi=5 if mid==0 and (160<pt[0]<214 and 503<pt[2]<569)else mid;ix=len(VV);VV.extend(a);FF.append([ix,ix+1,ix+2]);MM.append(mi)
for tri,mi in zip(F[keep],M[keep]):
 a=V[tri];mi=int(mi)
 if mi==1 or a[:,0].max()<32 or a[:,0].min()>332 or a[:,2].max()<386 or a[:,2].min()>686:addpoly(a,mi);continue
 rem=list(a);outer=[]
 for axis,c,sg in rect:
  ex=clip(rem,axis,c,-sg)
  if len(ex)>=3:outer.append(ex)
  rem=clip(rem,axis,c,sg)
  if len(rem)<3:break
 if len(rem)<3:addpoly(a,mi);continue
 for e in outer:addpoly(e,mi)
 rem2=np.array(rem);xlo=max(32,int(np.floor(rem2[:,0].min()/4)*4));xhi=min(332,int(np.ceil(rem2[:,0].max()/4)*4));zlo=max(386,int(np.floor((rem2[:,2].min()-386)/4)*4+386));zhi=min(686,int(np.ceil((rem2[:,2].max()-386)/4)*4+386))
 for x in range(xlo,xhi,4):
  r0=clip(clip(rem,0,x,1),0,x+4,-1)
  if len(r0)<3:continue
  for z in range(zlo,zhi,4):
   r1=clip(clip(r0,2,z,1),2,z+4,-1)
   if len(r1)>=3:addpoly(r1,mi,True)
terrain=mesh('1656 continuous graded mapped terrain',VV,FF,MM,mats);bpy.data.objects.remove(oldterrain,do_unlink=True)
# Nearby source-supported facades; select only faces with better aggregate
# raw reserve comparison, plus mapped volumes. Unselected photo alpha
# is not rendered. Strictly inferred physical fallback.
N=J/'signal-near-facade-candidate-1653';q=json.load(open(N/'near-facades-public.json'));data=np.load(N/'near-facades-geometry-private.npz');sel=set()
for b in q['buildings']:
 for face in b['faces']:
  rv=face['reserveAppearance']; 
  if rv and sum(r['consensusRGBMAE']*r['eligibleTexels']for r in rv)<sum(r['flatFaceRGBMAE']*r['eligibleTexels']for r in rv):sel.add(f"{b['way']}-face-{face['edge']}-dusk-consensus-private.png")
nm=[]
for m in q['materials']:
 mt=m0('1656 '+m['name'],m['rgb'],m['roughness']);noise_bump(mt,30,.15,.015);n=mt.node_tree.nodes;l=mt.node_tree.links;bs=n.get('Principled BSDF')
 # Geometry-local metric facade bands outside corroborated source.
 if 'facade' in m['name']:
  geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0])
  v0=n.new('ShaderNodeTexBrick');v0.inputs['Scale'].default_value=.3;v0.inputs['Brick Width'].default_value=.85;v0.inputs['Row Height'].default_value=1.15
  xyz=n.new('ShaderNodeCombineXYZ');l.new(sep.outputs['X'],xyz.inputs[0]);l.new(sep.outputs['Z'],xyz.inputs[1]);l.new(xyz.outputs[0],v0.inputs['Vector']);v0.inputs['Color1'].default_value=(*m['rgb'],1);v0.inputs['Color2'].default_value=(*np.array(m['rgb'])*.82,1);v0.inputs['Mortar'].default_value=(.045,.05,.05,1);v0.inputs['Mortar Size'].default_value=.025;l.new(v0.outputs['Color'],bs.inputs['Base Color'])
 if m.get('observedAtlas') in sel:
  t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(N/m['observedAtlas']));t.extension='CLIP';u=n.new('ShaderNodeTexCoord');l.new(u.outputs['UV'],t.inputs[0]);em=n.new('ShaderNodeEmission');l.new(t.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.94;mx=n.new('ShaderNodeMixShader');l.new(t.outputs['Alpha'],mx.inputs[0]);l.new(bs.outputs[0],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],n.get('Material Output').inputs[0]);mt.cycles.emission_sampling='NONE'
 nm.append(mt)
near=mesh('1656 three mapped near historic-context bodies',data['V'],data['F'],data['M'],nm,data['UV'])
# Actual visibility audit of lower observed floor and upper centerline.
P=np.load(J/'signal-plaza-paving-bands-candidate/continuous-plaza-geometry-v1-private.npz');Q=P['V'][P['F'][::30]].mean(1);bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();floor=[];upper=[]
def ray(q,d=.0):
 h,pt,n,i,o,_=s.ray_cast(dg,world(q+[0,2,0]),Vector((0,0,-1)),distance=2.5);return {'firstHit':o.name if h else None,'heightDeltaM':float(pt.z-q[1])if h else None}
for q0 in Q:floor.append(ray(q0))
for t0 in np.linspace(234,265,125):
 q0=np.array([np.interp(t0,sta,Cpath[:,k])for k in range(3)]);upper.append(ray(q0))
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cases={'source65-context':(C[65],np.array([191.,-5.5,546.8]),850),'source62-context':(C[62],np.array([191.5,-4.1,518.]),720)}
for st in (242,245,251):
 qq=np.array([np.interp(st,sta,Cpath[:,i])for i in range(3)]);cases[f'upper-eye-{st}']=(qq+[0,1.65,0],qq+[-20,-1.,6],750)
rep={'scopedDeckFacesCut':removed,'oldApproxRailAndWallTrianglesRemoved':int(bad.sum()),'newRailWallTriangles':len(rail.data.polygons),'fitReservedMedianPx':A['medianReservePx'],'priorChartReservedMedianPx':A['priorEightMeterRailReserveMedianPx'],'fittedWidthAt245M':width(245.),'renderableUpperFloorCenterlineSamples':upper,'sameLowerFloorRays':floor,'continuousTerrainTriangles':len(terrain.data.polygons),'localSubdividedTerrainTriangles':insideCount,'selectedAtlasFiles':sorted(sel),'nearBuildingTriangles':len(near.data.polygons),'limits':'Rail observed fitting constrains 237–259m interval; 233–237 and259–266 transitions are inferred, foot/top height hits .75m lower bound; no public access or safety certification. Continuous lower backing grade is inferred, road/vegetation/traffic and skyline still incomplete. New face textures selected by raw reserve aggregate, not whole-scene photorealism.','views':[]}
(O/'rail-context-public.json').write_text(json.dumps(rep,indent=2));cam=s.camera;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';s.cycles.samples=16;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.render.resolution_x=1080;s.render.resolution_y=720
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['source65-context','source62-context','upper-eye-245']
for k in keys:
 c,t,ff=cases[k];cam.location=world(c);cam.rotation_euler=(world(t)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*ff/1080;s.render.filepath=str(O/(k+'.png'));start=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'id':k,'camera':c.tolist(),'seconds':time.time()-start});(O/'rail-context-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-rail-context-1656.blend'))
