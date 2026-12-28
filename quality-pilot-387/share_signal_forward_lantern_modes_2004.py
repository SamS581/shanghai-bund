"""Share exact source-tested forward upper promenade lantern into receiver
night/day, actual ground support verified. Modeled warm area light, not
photometric or electrical measurement."""
import bpy,numpy as np,sys,json,hashlib
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','night');name='2004 recovered forward upper promenade lantern';assert name not in bpy.data.objects;src=R/'signal-dusk-balcony-front-lantern-2004-trial.blend';assert src.exists();s=bpy.context.scene
L=json.loads((R/'upper-lantern-front-native-fit-private.json').read_text());p=np.asarray(L['cap']);lower=np.asarray(L['bottom'])[1];deps=bpy.context.evaluated_depsgraph_get();support=[]
for dx,dz in ((0,0),(.15,0),(-.15,0),(0,.15),(0,-.15)):
 loc=Vector((p[0]+dx,-p[2]-dz,lower-.15))
 for _ in range(25):
  hit,l,n,ix,ob,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=12)
  if not hit:break
  if n.z>.65 and any(k in ob.name.lower()for k in ('promenade','deck','upper path','paving'))and 2<p[1]-l.z<7:support.append(float(l.z));break
  loc=l+Vector((0,0,-.025))
with bpy.data.libraries.load(str(src),link=False)as(a,b):
 assert name in a.objects;b.objects=[name]
o=b.objects[0];s.collection.objects.link(o);bpy.context.view_layer.update();m=o.data;V=np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices],dtype='<f4');F=np.asarray([q for p in m.polygons for q in p.vertices],dtype='<i4');sha=hashlib.sha256(V.tobytes()+F.tobytes()).hexdigest();D=json.loads((R/'upper-lantern-front-build-dusk-public.json').read_text());assert sha==D['geometrySHA256'],(sha,D['geometrySHA256']);base=V[:,2].min();print('receiver support',support,'source foot base',float(base),flush=True);assert len(support)==5 and np.ptp(support)<.03 and abs(np.median(support)-base)<.02;shade=next(mat for mat in m.materials if 'opal' in mat.name).node_tree.nodes.get('Principled BSDF');shade.inputs['Emission Strength'].default_value=0 if mode=='day'else 2.;energy=0.
if mode=='night':
 energy=520.;d=bpy.data.lights.new('2004 forward lantern modeled night downlight','AREA');d.energy=energy;d.color=(1.,.88,.60);d.shape='DISK';d.size=.45;lt=bpy.data.objects.new('2004 forward lantern modeled night downlight',d);s.collection.objects.link(lt);lt.location=(p[0],-p[2],lower+.02);lt.rotation_euler=(0,0,0)
rep={'mode':mode,'worldGeometrySHA256':sha,'deckSupportCount':len(support),'heightM':float(p[1]-base),'modeledAreaEnergyW':energy,'limits':'Exact source-supported approximate fixture geometry and receiver ground support; modeled day/night materials and warm local light, no measured photometry.'};print(rep,flush=True);(R/f'upper-lantern-forward-shared-{mode}-public.json').write_text(json.dumps(rep,indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-balcony-front-lantern-2004-shared-trial.blend'),compress=False)
