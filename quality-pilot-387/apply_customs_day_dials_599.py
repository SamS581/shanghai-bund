"""Replace tinted dusk dial material with separate observed daylight dials.
Existing night/dusk emissive radiance and geometry retained for controlled
comparison. Report measured side dial positions and physical housing
intersection separately; do not blindly shift a dial through the wall."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';q=p/'customs-day-dials-599'
def W(v):return np.array([v[0],v[2],-v[1]])
D={1:np.array(json.load(open(p/'customs-north-clock-598/north-clock-fit-private.json'))['worldM']),3:np.array(json.load(open(p/'customs-south-clock-592/south-clock-fit-private.json'))['worldM'])}
F=json.load(open(p/'west-clock-483-face-report.json'));normal=np.array(F['faceNormalWorld']);t=np.cross([0.,1.,0.],normal);t/=np.linalg.norm(t)
rows=[]
for i,name in [(0,'east'),(1,'north'),(3,'south')]:
 o=bpy.data.objects[f'corrected clock face 483 {i}'];ma=o.data.materials[0].copy();ma.name=f'599 Customs {name} observed daylight dial';o.data.materials[0]=ma
 N=ma.node_tree.nodes;L=ma.node_tree.links;bs=N.get('Principled BSDF');im=N.new('ShaderNodeTexImage');im.name='599 observed rectified daytime dial';im.image=bpy.data.images.load(str(q/f'{name}-day-albedo.png'));im.image.pack();im.extension='CLIP';L.new(im.outputs['Color'],bs.inputs['Base Color'])
 C=W(o.matrix_world@o.data.vertices[0].co);r={'face':name,'existingCenterWorldM':C.tolist()}
 if i in D:
  d=t if i==1 else -t;delta=D[i]-C;r.update(measuredCenterWorldM=D[i].tolist(),deltaM=delta.tolist(),normalResidualM=float(delta@d),tangentialResidualM=float(delta@normal),verticalResidualM=float(delta[1]))
 rows.append(r)
# Record housing vertex bounds at the clock elevation for subsequent shell fit.
h=[]
for j in [3,13,14,15,17,19,20]:
 o=bpy.data.objects[f'landmark 178407318 part {j}'];V=np.array([W(o.matrix_world@v.co) for v in o.data.vertices]);v=V[(V[:,1]>49)&(V[:,1]<57)]
 if len(v):h.append(dict(part=j,vertices=len(v),eastBoundsM=[float((v@normal).min()),float((v@normal).max())],northBoundsM=[float((v@t).min()),float((v@t).max())],verticalBoundsM=[float(v[:,1].min()),float(v[:,1].max())]))
(q/'scene-report-public.json').write_text(json.dumps({'dials':rows,'housingGeometry':h,'limits':'Daylight material change only; side clock geometry requires independent housing fit. Actual face detail contrast-normalized from licensed public daytime references. Dusk/night material unaltered.'},indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-599-customs-day-dials-candidate.blend'))
