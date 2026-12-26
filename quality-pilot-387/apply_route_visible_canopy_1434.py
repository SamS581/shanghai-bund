"""Visibility-guided full-route measured canopy infill. Compare actual active
physical leaf instance vertex occupancy to source-supported metric cells.
Only sample new curved non-billboard leaves where the existing physical
scene is genuinely sparse, outside navigation. Bounded memory, optional
mode. Actual appearance reserve / translated skyline and tree validation."""
import bpy,json,numpy as np,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/route-native-canopy-1410';D=np.load(p/'route-corroborated-canopy-1410-private.npz');R=json.load(open(p/'route-canopy-1410-public.json'));V=D['positions'];rgb=D['sourceDuskRGB'];support=D['stereoSupport'];pitch=float(D['pitchM']);N=len(V);assert len(V)>1000 and R['qualifiedRouteTiles']>=8
origin=np.floor(V.min(0)/pitch).astype('i8')-3;end=np.floor(V.max(0)/pitch).astype('i8')+4;shape=end-origin+1;stride=np.array([shape[1]*shape[2],shape[2],1],dtype='i8')
def key(a):return (a-origin)@stride
lo=V.min(0)-pitch;hi=V.max(0)+pitch;bpy.app.driver_namespace['apply_selected_923']('dusk');bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();cache={};hits=[];visited=0;sampled=0
for it in dg.object_instances:
 ob=it.object
 if ob.type!='MESH' or ob.hide_render or (it.is_instance and it.parent and it.parent.hide_render):continue
 mats=[m.name.lower() for m in ob.data.materials if m];nm=ob.name.lower();eligible=any(any(x in m for x in ('leaf','leaves','foliage')) and not any(x in m for x in ('trunk','branch','bark','opacity')) for m in mats)
 if not eligible:continue
 A=np.array(it.matrix_world,'f8');bb=np.asarray([list(v) for v in ob.bound_box]);b=bb@A[:3,:3].T+A[:3,3];b=b[:,[0,2,1]]*[1,1,-1]
 if not ((b.min(0)<=hi)&(b.max(0)>=lo)).all():continue
 name=ob.data.name
 if name not in cache:
  a=np.empty(len(ob.data.vertices)*3,'f4');ob.data.vertices.foreach_get('co',a);a=a.reshape(-1,3);step=7 if '753' in nm else 4 if len(a)>30000 else 2;cache[name]=a[::step].copy()
 arr=cache[name]@A[:3,:3].T+A[:3,3];arr=arr[:,[0,2,1]]*[1,1,-1];ok=((arr>=lo)&(arr<=hi)).all(1);arr=arr[ok]
 if not len(arr):continue
 ij=np.floor(arr/pitch).astype('i8');k=key(ij);hits.append(k);visited+=1;sampled+=len(arr)
assert hits,'No actual physical foliage occupancy from scene audit'
keys,counts=np.unique(np.concatenate(hits),return_counts=True);ij=np.floor(V/pitch).astype('i8');count=np.zeros(N,'i8');near=np.zeros(N,'i8')
def lookup(k):
 ix=np.searchsorted(keys,k);ok=(ix<len(keys))&(keys[np.minimum(ix,len(keys)-1)]==k);return np.where(ok,counts[np.minimum(ix,len(keys)-1)],0)
count=lookup(key(ij))
# Cell-level direct occupancy and immediate 26-neighbor support. The
# latter makes selection conservative near existing actual physical leaf
# geometry; no opaque mass or artificial duplicate canopy.
for x in (-1,0,1):
 for y in (-1,0,1):
  for z in (-1,0,1):near+=lookup(key(ij+[x,y,z]))
# Source-backed sparse cells only, then actual active-scene ray gap audit.
# Separate camera source roles from 1433, no appearance holdout fit.
sel=(count==0)&(near<=2);rawEmpty=sel.copy();rng=np.random.default_rng(1434);tiles=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']['tiles'];chosen=[];rows=[]
G=np.load(p/'visibility-camera-candidates-1433-private.npz');assert np.allclose(G['positions'],V);FC=G['fitCameraIndex'];RC=G['geometryReserveCameraIndex'];cent=G['cameraCenters']
from mathutils import Vector
scene=bpy.context.scene
def vis(idx,j):
 C=cent[j];T=V[idx];P=Vector((C[0],-C[2],C[1]));Q=Vector((T[0],-T[2],T[1]));D=Q-P;dist=D.length;D.normalize();remaining=dist-.24
 # If a render-hidden object is present in viewport BVH, transparently
 # skip small bounded number of hits. Conservative fail on ambiguity.
 for k in range(6):
  if remaining<=0:return True
  ok,loc,normal,face,ob,mat=scene.ray_cast(dg,P,D,distance=remaining)
  if not ok:return True
  original=getattr(ob,'original',ob)
  if not getattr(original,'hide_render',False):return False
  dx=(loc-P).length+.035;P=loc+D*.035;remaining-=dx
 return False
checked=0;fitVisible=np.zeros(N,'u1');reserveVisible=np.zeros(N,'u1')
for t in tiles:
 z0,z1=t['boundsXZ'][1::2];a=(V[:,2]>=z0)&(V[:,2]<z1);ix=np.flatnonzero(a&sel&((FC>=0).sum(1)>=2)&((RC>=0).sum(1)>=1));initial=len(ix)
 if t['tile']=='tile-12':ix=np.array([],dtype='i4')
 if len(ix)>1800:
  w=np.minimum(support[ix],16);ix=rng.choice(ix,1800,replace=False,p=w/w.sum())
 for i in ix:
  for j in FC[i]:
   if j>=0:fitVisible[i]+=vis(i,j)
  # Require two source-fit visible directions; reserve is independent
  # geometry-only ray visibility, no whole appearance pixel used.
  if fitVisible[i]>=2:
   for j in RC[i]:
    if j>=0:reserveVisible[i]+=vis(i,j)
 checked+=len(ix);ok=ix[(fitVisible[ix]>=2)&(reserveVisible[ix]>=1)]
 if len(ok)>550:
  w=np.minimum(support[ok],16)*fitVisible[ok];ok=rng.choice(ok,550,replace=False,p=w/w.sum())
 chosen.extend(ok.tolist());rows.append({'tile':t['tile'],'sourceCorroboratedCells':int(a.sum()),'existingDirectOccupiedCells':int((a&(count>0)).sum()),'existingNeighborhoodSupportedCells':int((a&(near>2)).sum()),'sparseCandidateCells':int((a&sel).sum()),'initialColorSemanticRayCandidates':initial,'actualRayCheckedCells':len(ix),'visibleInTwoFitCameras':int((fitVisible[ix]>=2).sum()),'visibleInIndependentGeometryReserve':int(((fitVisible[ix]>=2)&(reserveVisible[ix]>=1)).sum()),'boundedInfillCells':len(ok),'farSouthDeferred':t['tile']=='tile-12'})
 print('1434 visible gap tile',rows[-1],flush=True)
chosen=np.asarray(chosen,'i4');rep={'sourceCorroboratedCells':N,'sampledActiveLeafObjects':visited,'sampledExistingVertices':sampled,'existingDirectOccupiedCells':int((count>0).sum()),'existingNeighborhoodSupportedCells':int((near>2).sum()),'sparseCandidateCells':int(sel.sum()),'actualRayCheckedCells':checked,'fitVisibleCellCount':int((fitVisible>=2).sum()),'geometryReserveVisibleCellCount':int(((fitVisible>=2)&(reserveVisible>=1)).sum()),'boundedInfillCells':len(chosen),'rows':rows,'limits':'Actual active physical leaf vertex sampling is approximate occupancy; conservative neighboring voxel test and source-visible actual scene BVH ray gap gate, measured stereo/semantic volume. BVH visibility is approximate for instances and hidden render objects; actual render validation needed. No exact individual leaf observation or selected/rendered result.'};(p/'scene-audit-1434-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(p/'active-leaf-occupancy-1434-private.npz',positions=V,existingDirect=count,existingNeighborhood=near,chosenIndices=chosen,fitVisible=fitVisible,reserveVisible=reserveVisible);print('1434 active foliage occupancy',rep,flush=True)
if os.getenv('BUND_ROUTE_CANOPY_AUDIT_ONLY','0')=='1' or len(chosen)<20:raise RuntimeError('Insufficient visible corroborated cells or audit-only mode; no new foliage selected')
X=V[chosen];C=rgb[chosen].astype('f4')/255;num=np.clip(14+support[chosen]//2,18,24).astype(int);Nleaf=int(num.sum());centers=np.repeat(X,num,axis=0)+rng.uniform(-pitch*.36,pitch*.36,(Nleaf,3));rgb=np.repeat(C,num,axis=0);norm=rng.normal(size=(Nleaf,3));norm[:,1]*=1.35;norm/=np.linalg.norm(norm,axis=1)[:,None];u=rng.normal(size=norm.shape);u-=norm*(u*norm).sum(1)[:,None];u/=np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-8);v=np.cross(norm,u);length=rng.uniform(.075,.15,Nleaf);width=length*rng.uniform(.55,.86,Nleaf);curve=length*rng.uniform(.035,.11,Nleaf)
shape2=np.array([[-.50,0],[-.25,-.29],[-.10,-.43],[.02,-.27],[.23,-.42],[.50,0],[.23,.42],[.02,.27],[-.10,.43],[-.25,.29],[0,0]])
verts=centers[:,None,:]+u[:,None,:]*length[:,None,None]*shape2[None,:,0,None]+v[:,None,:]*width[:,None,None]*shape2[None,:,1,None];verts[:,-1,:]+=norm*curve[:,None];verts=verts[:,:,[0,2,1]];verts[:,:,1]*=-1;faces=(np.arange(Nleaf)[:,None,None]*11+np.array([[i,(i+1)%10,10] for i in range(10)])[None]).reshape(-1,3).astype('i4');me=bpy.data.meshes.new('1434 route corroborated individual curved foliage');me.vertices.add(verts.shape[0]*verts.shape[1]);me.vertices.foreach_set('co',verts.astype('f4').ravel());me.loops.add(faces.size);me.loops.foreach_set('vertex_index',faces.ravel());me.polygons.add(len(faces));me.polygons.foreach_set('loop_start',np.arange(len(faces),dtype='i4')*3);me.polygons.foreach_set('loop_total',np.full(len(faces),3,'i4'));me.update(calc_edges=True);me.validate(verbose=False)
Y=rgb@np.array([.2126,.7152,.0722]);bin=np.clip(np.digitize(Y,np.quantile(Y,np.linspace(0,1,9))[1:-1]),0,7);mats=[]
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
for k in range(8):
 obs=np.median(rgb[bin==k],0);l=np.clip(lin(obs)*4.+np.array([.012,.018,.005]),.008,.20)
 # Actual dusk colors are observed radiance; use bounded physical
 # albedo analogue, not emission, avoiding bright floating artifacts.
 # Day green source palette remains approximate, preserve geometry across modes.
 daybase=np.clip(lin(np.array([.149,.173,.082]))*2.5*(.65+k*.12),.009,.20)
 ma=bpy.data.materials.new('1434 source-informed physical route leaf '+str(k));ma.use_nodes=True;n=ma.node_tree.nodes;L=ma.node_tree.links;b=n.get('Principled BSDF');out=n.get('Material Output');b.inputs['Base Color'].default_value=(*l,1);b.inputs['Roughness'].default_value=.76;b.inputs['Subsurface Weight'].default_value=.035;trans=n.new('ShaderNodeBsdfTranslucent');trans.inputs[0].default_value=(*np.clip(l*1.2,0,.3),1);mix=n.new('ShaderNodeMixShader');mix.inputs[0].default_value=.13;L.new(b.outputs[0],mix.inputs[1]);L.new(trans.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],out.inputs['Surface']);me.materials.append(ma);mats.append((b,trans,l,daybase))
me.polygons.foreach_set('material_index',np.repeat(bin.astype('i4'),10));me.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=bool));obj=bpy.data.objects.new('1434 route measured sparse canopy infill',me);bpy.context.collection.objects.link(obj);obj.hide_render=True;prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);modes=os.getenv('BUND_ROUTE_CANOPY_MODES','day,dusk,night').split(',');obj.hide_render=not(m in modes and os.getenv('BUND_ROUTE_CANOPY','0')=='1')
 for b,tr,l,day in mats:
  c=day if m=='day' else l;b.inputs['Base Color'].default_value=(*c,1);tr.inputs[0].default_value=(*np.clip(c*1.2,0,.3),1)
bpy.app.driver_namespace['apply_selected_923']=mode
rep.update({'actualConstructedCurvedLeaves':Nleaf,'triangles':len(faces),'dayPalette':'bounded local source green material analogue, not exact seasonal full-route reflectance'});(p/'scene-infill-1434-public.json').write_text(json.dumps(rep,indent=2));print('1434 physical leaves',Nleaf,flush=True)
