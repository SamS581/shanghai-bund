"""Day-only physical foliage infill in cross-date supported stereo voxels,
excluding cells already occupied by sampled active physical leaf geometry.
No opaque shell or camera-facing billboard. Source-native color is a
bounded albedo proxy. Actual appearance-reserve and translated views
must beat existing vegetation before selection."""
import bpy,json,numpy as np,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349/cross-date-canopy-1386';D=np.load(p/'corroborated-day-canopy-1386-private.npz');R=json.load(open(p/'canopy-1386-public.json'))
assert all(x['selectedGreenFraction']>x['rawGreenFraction'] and x['selectedSkyFraction']<.005 for x in R['geometryReserveChecks']);V=D['positions'];pitch=float(D['pitchM']);N=len(V);keys=np.floor(V/pitch).astype('i4');# account for floating representations of the voxel center
idx={tuple(z):i for i,z in enumerate(keys)};count=np.zeros(N,'i4');lo=V.min(0)-pitch;hi=V.max(0)+pitch
bpy.app.driver_namespace['apply_selected_923']('day');bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();cache={};visited=0;sampled=0
for it in dg.object_instances:
 ob=it.object
 if ob.type!='MESH' or ob.hide_render or (it.is_instance and it.parent and it.parent.hide_render):continue
 mats=[m.name.lower() for m in ob.data.materials if m];nm=ob.name.lower()
 eligible=any(any(x in m for x in ('leaf','leaves','foliage')) and not any(x in m for x in ('trunk','branch','bark','opacity')) for m in mats)
 if not eligible:continue
 A=np.array(it.matrix_world,'f8');bb=np.asarray([list(v) for v in ob.bound_box]);b=bb@A[:3,:3].T+A[:3,3];b=b[:,[0,2,1]]*[1,1,-1]
 if not ((b.min(0)<=hi)&(b.max(0)>=lo)).all():continue
 key=ob.data.name
 if key not in cache:
  # Sample true existing leaf vertices. For individually modeled curved
  # leaves, one or two vertices approximates occupancy of each leaf.
  a=np.empty(len(ob.data.vertices)*3,'f4');ob.data.vertices.foreach_get('co',a);a=a.reshape(-1,3);stride=7 if '753' in nm else 4 if len(a)>30000 else 2;cache[key]=a[::stride].copy()
 arr=cache[key]@A[:3,:3].T+A[:3,3];arr=arr[:,[0,2,1]]*[1,1,-1];sel=((arr>=lo)&(arr<=hi)).all(1);arr=arr[sel]
 if not len(arr):continue
 kk,nc=np.unique(np.floor(arr/pitch).astype('i4'),axis=0,return_counts=True)
 for k,c in zip(kk,nc):
  j=idx.get(tuple(k))
  if j is not None:count[j]+=int(c)
 visited+=1;sampled+=len(arr)
# Only add to genuinely empty/very sparse cells. Existing active leaves
# remain, no replacement. Keep infill bounded to corroborated volume.
sel=count<=1;X=V[sel];C=D['color'][sel];support=D['daySupport'][sel];stereo=D['stereoSupport'][sel];maxCells=3200;rng=np.random.default_rng(1387)
if len(X)>maxCells:
 prob=np.minimum(stereo,18)*support;take=rng.choice(len(X),maxCells,replace=False,p=prob/prob.sum());X=X[take];C=C[take];support=support[take];stereo=stereo[take]
assert len(X)>20,{'existingOccupiedCells':int((count>1).sum()),'candidateCells':len(X)}
num=np.clip(10+support*2,14,24).astype(int);Nleaf=int(num.sum());centers=np.repeat(X,num,axis=0)+rng.uniform(-pitch*.39,pitch*.39,(Nleaf,3));rgb=np.repeat(C,num,axis=0);# Actual physical leafy forms, slight curved irregular lobes, no flat cards.
norm=rng.normal(size=(Nleaf,3));norm[:,1]*=1.35;norm/=np.linalg.norm(norm,axis=1)[:,None];u=rng.normal(size=norm.shape);u-=norm*(u*norm).sum(1)[:,None];u/=np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-8);v=np.cross(norm,u);length=rng.uniform(.085,.17,Nleaf);width=length*rng.uniform(.55,.86,Nleaf);curve=length*rng.uniform(.035,.11,Nleaf)
coords=np.array([[-.50,0],[-.25,-.29],[-.10,-.43],[.02,-.27],[.23,-.42],[.50,0],[.23,.42],[.02,.27],[-.10,.43],[-.25,.29],[0,0]])
verts=centers[:,None,:]+u[:,None,:]*length[:,None,None]*coords[None,:,0,None]+v[:,None,:]*width[:,None,None]*coords[None,:,1,None];verts[:,-1,:]+=norm*curve[:,None];verts=verts[:,:,[0,2,1]];verts[:,:,1]*=-1;faces=(np.arange(Nleaf)[:,None,None]*11+np.array([[i,(i+1)%10,10] for i in range(10)])[None]).reshape(-1,3).astype('i4')
me=bpy.data.meshes.new('1387 cross-date source corroborated curved foliage');me.vertices.add(verts.shape[0]*verts.shape[1]);me.vertices.foreach_set('co',verts.astype('f4').ravel());me.loops.add(faces.size);me.loops.foreach_set('vertex_index',faces.ravel());me.polygons.add(len(faces));me.polygons.foreach_set('loop_start',np.arange(len(faces),dtype='i4')*3);me.polygons.foreach_set('loop_total',np.full(len(faces),3,'i4'));me.update(calc_edges=True);me.validate(verbose=False)
Y=rgb@np.array([.2126,.7152,.0722]);bin=np.clip(np.digitize(Y,np.quantile(Y,np.linspace(0,1,9))[1:-1]),0,7)
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
for k in range(8):
 col=np.median(rgb[bin==k],0);linear=np.clip(lin(col)*2.5,.005,.23);ma=bpy.data.materials.new('1387 day observed green physical leaf '+str(k));ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;b=n.get('Principled BSDF');out=n.get('Material Output');b.inputs['Base Color'].default_value=(*linear,1);b.inputs['Roughness'].default_value=.74;b.inputs['Subsurface Weight'].default_value=.035;trans=n.new('ShaderNodeBsdfTranslucent');trans.inputs[0].default_value=(*np.clip(linear*1.25,0,.3),1);mix=n.new('ShaderNodeMixShader');mix.inputs[0].default_value=.16;l.new(b.outputs[0],mix.inputs[1]);l.new(trans.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);me.materials.append(ma)
me.polygons.foreach_set('material_index',np.repeat(bin.astype('i4'),10));me.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=bool));obj=bpy.data.objects.new('1387 bounded source corroborated native-day canopy infill',me);bpy.context.collection.objects.link(obj);obj.hide_render=True
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);obj.hide_render=not(m=='day' and os.getenv('BUND_CROSS_DATE_DAY_CANOPY','0')=='1')
bpy.app.driver_namespace['apply_selected_923']=mode
r={'corroboratedCells':N,'existingOccupiedCells':int((count>1).sum()),'emptyOrSparseCells':int(sel.sum()),'infillCells':len(X),'sampledActiveLeafObjects':visited,'sampledExistingVerticesInBounds':sampled,'physicalCurvedLeaves':Nleaf,'triangles':len(faces),'limits':'Actual cross-date stereo plus green image support, sampled current physical leaf occupancy approximate. Small inferred leaf forms/BRDF, day only optional. Must pass actual rendered independent appearance and walking comparisons.'};(p/'scene-1387-public.json').write_text(json.dumps(r,indent=2));print('1387 bounded canopy infill',r,flush=True)
