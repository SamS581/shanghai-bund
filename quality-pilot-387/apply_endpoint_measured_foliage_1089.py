"""Actual corroborated endpoint foliage depth volume, supplementing sparse
1067 physical silhouettes with small individual leaves. Existing trunks and
anonymous visitors remain optional. All new foliage outside navigation; no
claim of measured individual leaves or exact botanical species."""
import bpy,json,numpy as np,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/endpoint-surface-1052/foliage-depth-1088';rng=np.random.default_rng(1089)
cols=[(.035,.069,.024),(.055,.092,.032),(.075,.105,.035),(.09,.106,.040),(.038,.055,.022),(.10,.128,.046)]
mats=[]
for i,c in enumerate(cols):
 m=bpy.data.materials.new('1089 physical late-season green leaf '+str(i));m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=.79;b.inputs['Subsurface Weight'].default_value=.035;mats.append(m)
objects=[];rows=[]
for direction in ('north','south'):
 D=np.load(p/(direction+'-crown-voxels-1088-private.npz'));X=D['positions'];S=D['support'];X=X[:,[0,2,1]]*[1,-1,1];vs=[];fs=[];mi=[];start=0
 for center,support in zip(X,S):
  # Denser leaf distribution where many independent camera depth maps agree.
  # Literal geometry with individually varied leaf orientation and size.
  K=(7+int(min(support,12))) if os.environ.get('BUND_MEASURED_FOLIAGE_REPLACE')=='1' else (28+int(min(support,12))*2);C=center+rng.uniform(-.37,.37,(K,3));A=rng.normal(size=(K,3));A/=np.linalg.norm(A,axis=1,keepdims=True);B=rng.normal(size=(K,3));B-=A*(A*B).sum(1)[:,None];B/=np.linalg.norm(B,axis=1,keepdims=True);length=rng.uniform(.12,.24,K) if os.environ.get('BUND_MEASURED_FOLIAGE_REPLACE')=='1' else rng.uniform(.075,.18,K);width=length*rng.uniform(.5,.85,K);A*=length[:,None]/2;B*=width[:,None]/2;V=np.stack([C-A,C-B,C+A,C+B],1).reshape(-1,3);vs.append(V);fs.append(np.arange(start,start+4*K).reshape(K,4));start+=4*K;mi.extend(rng.integers(0,len(mats),K).tolist())
 if not vs:continue
 verts=np.concatenate(vs);faces=np.concatenate(fs);me=bpy.data.meshes.new('1089 '+direction+' independently supported leaves');me.from_pydata(verts.tolist(),[],faces.tolist());me.update();ob=bpy.data.objects.new('1089 '+direction+' source-voxel foliage',me);bpy.context.collection.objects.link(ob);objects.append(ob)
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',mi);rows.append({'direction':direction,'qualifiedVoxelCenters':len(X),'physicalLeafQuads':len(faces)})
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for o in objects:o.hide_render=mode!='dusk'
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1089-public.json').write_text(json.dumps({'rows':rows,'boundedMemoryReplacement':os.environ.get('BUND_MEASURED_FOLIAGE_REPLACE')=='1','limits':'Bounded 3-D modeled leaf geometry in 0.75m stereo-supported foliage voxels; no exact individual leaf or canopy completeness claim. Outside route, dusk candidate only.'},indent=2));print('1089',rows,flush=True)
# Read-only daytime material audit reused after this actual render.
if not (Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/indexed-graph-1104-private.json').exists():exec(compile((Path.cwd()/'quality-pilot-387/export_active_north_day_1104.py').read_text(),'north_day_source_export','exec'),{'__name__':'__main__'})
