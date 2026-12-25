"""Additional botanical 3D twigs only at central training-supported locations.
Relative observed leaf tone adjusts existing CC0 botanical texture modestly;
full foliage structure remains an approximation. No held-out color is read."""
import bpy,numpy as np,json,math
from pathlib import Path
from mathutils import Vector,Euler
p=Path.cwd()/'quality-pilot-387';d=p/'central-canopy-703';D=np.load(d/'dense-canopy-candidates-private.npz');A=np.load(d/'relative-color-704-private.npz');P=D['positions'];support=D['support'];col=A['color'];count=A['count'];assert np.array_equal(A['positions'],P)
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);rng=np.random.default_rng(706);lum=col@[.2126,.7152,.0722];base=float(np.median(lum[count>=3]));print('706 color baseline',base,flush=True)
# Shared mesh instances, only 3 bounded color classes. Multiply existing
# photographic leaf texture; preserve opacity, roughness and normals.
tints=[(.82,.57,.39),(1.,.79,.64),(1.06,1.02,.89)];templates=[]
for i in range(3):
 co=bpy.data.collections.get('measured foliage twig template 482 '+str(i));assert co
 ext=[]
 for o in co.objects:
  if o.type=='MESH':ext.append(np.array([o.matrix_world@Vector(v) for v in o.bound_box]))
 ext=np.concatenate(ext);extent=ext.max(0)-ext.min(0);copies=[]
 for j,tint in enumerate(tints):
  alt=bpy.data.collections.new(f'706 photographic leaf tone {i} {j}');alt.instance_offset=co.instance_offset
  for ob in co.objects:
   q=ob.copy()
   if q.type=='MESH':
    q.data=ob.data.copy()
    for k,ma in enumerate(q.data.materials):
     if ma is None or not ma.use_nodes:continue
     nm=f'706 {ma.name} tone {j}';mat=bpy.data.materials.get(nm)
     if mat is None:
      mat=ma.copy();mat.name=nm
      for bs in [x for x in mat.node_tree.nodes if x.type=='BSDF_PRINCIPLED']:
       socket=bs.inputs['Base Color']
       if socket.is_linked:
        l=mat.node_tree.links;n=mat.node_tree.nodes;prev=socket.links[0].from_socket;mul=n.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;mul.inputs[2].default_value=(*tint,1);l.new(prev,mul.inputs[1]);l.new(mul.outputs[0],socket)
       else:socket.default_value=tuple(min(1.,float(socket.default_value[k])*tint[k]) for k in range(3))+(1.,)
     q.data.materials[k]=mat
   alt.objects.link(q)
  copies.append(alt)
 templates.append((copies,extent))
# Stratify exact measured centers in along-route bands. Preserve existing
# measured clusters and retain gaps; do not fill the entire bounding box.
indices=[]
for z in np.arange(20,145,5):
 ids=np.where((P[:,2]>=z)&(P[:,2]<z+5)&(P[:,1]>2.15))[0]
 ids=rng.permutation(ids);indices.extend(ids[:130])
indices=np.array(indices,'i4');selected=[]
for i in indices:
 x,y,z=P[i]
 if x>np.interp(z,E[:,0],E[:,1])-4.2:continue
 j=int(rng.integers(3));cos,extent=templates[j];ratio=col[i,1]/max(col[i,0],1e-3);rank=1 if count[i]<3 else (0 if ratio<.62 or lum[i]<base*.60 else 2 if ratio>.80 and lum[i]>base*.83 else 1)
 o=bpy.data.objects.new(f'706 central actual foliage {i:05d}',None);bpy.context.collection.objects.link(o);o.instance_type='COLLECTION';o.instance_collection=cos[rank];o.location=(float(x),-float(z),float(y))
 width=float(rng.uniform(.85,1.10));s=width/max(extent[0],extent[1]);o.scale=(s,s,s);o.rotation_euler=Euler((float(rng.uniform(-.3,.3)),float(rng.uniform(-.3,.3)),float(rng.uniform(0,2*math.pi))),'XYZ');selected.append(i)
rep={'actualNewClusters':len(selected),'sourceCandidates':len(P),'medianIndependentCameraDepthSupport':float(np.median(support[selected])),'sourceColorGatedCenters':int((count[selected]>=3).sum()),'leafTemplateCount':3,'toneClasses':3,'widthM':[.85,1.10],'limits':'Actual supported centers, scaled CC0 botanical twig analogue, relative source tone merely approximate. Leaves are physical 3D mesh instances, no planes/card impostors. Requires independent views and clearance check.'};(d/'scene-706-public.json').write_text(json.dumps(rep,indent=2));print('706',rep,flush=True)
