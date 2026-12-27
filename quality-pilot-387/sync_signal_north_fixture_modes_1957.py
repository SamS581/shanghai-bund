"""Share verified fixed cart/canopy/cabinets and any accepted optional crowd.
Distinct day/night environments, same scene geometry, real walking renders.
No actual individual identities or same-date night appearance claims."""
import bpy,json,numpy as np,hashlib,time,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-fixture-modes-1957';O.mkdir(exist_ok=True);F=J/'signal-north-vendor-fixtures-1954';R=J/'signal-north-crowd-1953';mode=sys.argv[-1];assert mode in ('day','night')
expect=json.load(open(F/'fixtures-shared-geometry-hashes-public.json'));names=[x['name']for x in expect]
src=str(F/'signal-dusk-north-all-fixtures-1956.blend');s=bpy.context.scene;c=s.camera
with bpy.data.libraries.load(src,link=False) as (a,b):b.objects=[n for n in names if n in a.objects]
assert len(b.objects)==len(names)
coll=bpy.data.collections.new('1957 source-bounded northern fixture group');s.collection.children.link(coll)
for o in b.objects:coll.objects.link(o)
a=json.load(open(F/'magenta-canopy-render-public.json'))['movedAnonymousActors'];b1=json.load(open(F/'yellow-cabinet-render-public.json'))['relocatedSyntheticActors'];first={};last={}
for v in [*a,*b1]:first.setdefault(v['name'],v['oldLocation']);last[v['name']]=v['newLocation']
for k,v in last.items():
 o=bpy.data.objects[k];assert np.linalg.norm(np.array(o.location)-first[k])<.005,(mode,k,o.location,first[k]);o.location=v
bpy.context.view_layer.update()
def record(a):
 m=a.data;v=np.asarray([tuple(x.co)for x in m.vertices],dtype='<f4');idx=np.asarray([i for p in m.polygons for i in p.vertices],dtype='<i4');length=np.asarray([len(p.vertices)for p in m.polygons],dtype='<i4');mat=np.asarray([p.material_index for p in m.polygons],dtype='<i4');mods=[[x.type,float(x.width)if x.type=='BEVEL'else float(x.thickness)if x.type=='SOLIDIFY'else 0]for x in a.modifiers]
 return {'name':a.name,'geometrySHA256':hashlib.sha256(v.tobytes()+idx.tobytes()+length.tobytes()+mat.tobytes()).hexdigest(),'matrixSHA256':hashlib.sha256(np.asarray(a.matrix_world,dtype='<f4').tobytes()).hexdigest(),'faces':len(m.polygons),'modifiers':mods}
got=sorted([record(o)for o in b.objects],key=lambda x:x['name']);assert got==expect,'fixture geometry mismatch'
crowd=json.load(open(R/'north-crowd-render-public.json')) if (R/'north-crowd-render-public.json').exists() else None
cc=None;actors=[]
if crowd:
 cc=bpy.data.collections.new('1956 optional anonymous northern promenade crowd');s.collection.children.link(cc)
 for v in crowd['placements']:
  a=bpy.data.objects.new(v['object'],None);a.instance_type='COLLECTION';a.instance_collection=bpy.data.collections[v['asset']];cc.objects.link(a);a.location=v['position'];a.rotation_euler=v['rotation'];a.scale=v['scale']
 bpy.context.view_layer.update()
 for v in crowd['placements']:
  a=bpy.data.objects[v['object']];sha=hashlib.sha256(np.asarray(a.matrix_world,dtype='<f4').tobytes()).hexdigest();assert sha==v['matrixSHA256'],('crowd matrix mismatch',a.name);actors.append({'name':a.name,'matrixSHA256':sha})
# Lighting travels through mode environment. Display emitters remain same physical visual material,
# night/day inferred appearance because independent source at same date absent.
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24 if mode=='day'else 32;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][:,[0,2]];origin=np.array([185.,500.]);t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618]);q=(D-origin)@t;ac=(D-origin)@n;ix=np.argsort(q);q=q[ix];ac=ac[ix];xz=origin+12*t+np.interp(12,q,ac)*n;ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];iv=ob.matrix_world.inverted()
def W(p):return Vector((p[0],-p[2],p[1]))
ok,k,no,idx=ob.ray_cast(iv@W([xz[0],12,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30);assert ok;y=float((ob.matrix_world@k).z);P=np.array([xz[0],y+1.65,xz[1]]);f=np.array([-t[0],.02,-t[1]]);c.location=W(P);c.rotation_euler=(W(P+25*f)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=840;s.render.resolution_y=525;c.data.lens=36*620/1050
rep={'mode':mode,'limits':'Identical source-bound fixture geometry and moved anonymous actor transforms. Day/night appearance from modeled environment, not same-date photos. Optional static crowd hidden by default, no dynamics.', 'fixtureHashes':got,'movedSyntheticActors':last,'crowdHashes':actors,'views':[]}
def render(name):
 s.render.filepath=str(O/(mode+'-'+name+'.png'));t0=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-t0});(O/(mode+'-fixture-modes-public.json')).write_text(json.dumps(rep,indent=2))
if cc:
 cc.hide_render=True;bpy.context.view_layer.update()
render('selected')
if cc:
 cc.hide_render=False;bpy.context.view_layer.update();render('optional-density');cc.hide_render=True;bpy.context.view_layer.update()
rep['optionalHiddenDefault']=bool(cc);(O/(mode+'-fixture-modes-public.json')).write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-north-fixtures-1957.blend'))
