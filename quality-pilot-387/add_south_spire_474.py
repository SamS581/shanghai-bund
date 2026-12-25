"""Build the measured missing southern tower above its mapped podium.
The shared vertical axis and crown heights are from the frozen three-station
photo fit; body width, tier cross sections and antenna length are approximate."""
import bpy,json,numpy as np,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'south-spire-474-fit.json'));a=D['verticalAxisFit'];x=a['xM'];z=a['zM'];bot=-3.4;shoulder=a['shoulderM'];top=a['topM'];h=top-shoulder
# Align to measured city footprint's diagonal axes (approximately SW–NE).
# Rounded octagonal corners retain the straight main shaft.
theta=math.radians(-41);co,si=math.cos(theta),math.sin(theta)
baseRing=np.array([[-.40,-.5],[.40,-.5],[.5,-.40],[.5,.40],[.40,.5],[-.40,.5],[-.5,.40],[-.5,-.40]],dtype='f8')
levels=[(bot,32,30),(shoulder-5,32,30),(shoulder,30,29),(shoulder+h*.11,28,27),(shoulder+h*.26,25,24),(shoulder+h*.42,21,20),(shoulder+h*.58,17,16),(shoulder+h*.73,13,12),(shoulder+h*.88,7,7),(top,2.5,2.5),(top+1.5,1,1),(top+12,.35,.35)]
V=[];F=[];UV=[]
for height,w,d in levels:
 for u,v in baseRing:
  xx=u*w;zz=v*d;V.append((x+co*xx-si*zz,-(z+si*xx+co*zz),height));UV.append((u+0.5,(height-bot)/4.0))
N=len(baseRing)
for j in range(len(levels)-1):
 for i in range(N):F.append((j*N+i,j*N+(i+1)%N,(j+1)*N+(i+1)%N,(j+1)*N+i))
F.append(tuple(range((len(levels)-1)*N,len(levels)*N)))
key='solid south spire measured crown 474';m=bpy.data.meshes.new(key);m.from_pydata(V,[],F);m.update();o=bpy.data.objects.new(key,m);bpy.context.collection.objects.link(o);o.pass_index=5001
ma=bpy.data.materials.get('context glass curtainwall')
if ma is None and bpy.data.materials.get('southern physical modern'):ma=bpy.data.materials['southern physical modern']
if ma is None:
 with bpy.data.libraries.load(str(p/'quality-pilot-442-height-candidate.blend'),link=False) as (source,target):target.materials=['context glass curtainwall']
 ma=bpy.data.materials['context glass curtainwall']
ma=ma.copy();ma.name='southern spire physical 474';ma.use_fake_user=True;m.materials.append(ma);u=m.uv_layers.new(name='UVMap');ii=np.empty(len(m.loops),'i4');m.loops.foreach_get('vertex_index',ii);u.data.foreach_set('uv',np.asarray(UV,'f4')[ii].ravel())
rep={'actualGeometry':True,'worldAxis':a,'modelBodyDimensionsM':[32,30],'levels':len(levels),'uniqueTrainingStations':D['spireTop']['uniqueStations'],'medianNativeTrainingResidualPx':D['spireTop']['medianResidualPx'],'limits':'Crown and shoulder heights/location triangulated, body shape/width/antenna approximate; retain underlying mapped low podiums. Not a complete measured survey.'};(p/'south-spire-474-scene-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-474-spire-geometry-candidate.blend'))
