"""Evaluate same local optical model on selected A/B, preserving selected C/D and all geometry."""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-night-near-lantern-candidate-1708';P=J/'signal-lantern-render-1712';O=J/'signal-ab-optical-1750';O.mkdir(exist_ok=True)
s=bpy.context.scene;c=s.camera
d=json.load(open(A/'lantern-candidates-public.json'))['landmarks'];cams=json.load(open(P/'lantern-render-public.json'))['cameras'];rep={'limits':'Paired same camera A/B optical correction, estimated visual light output based on local photographic shadow/lit contrast. No fixture power claims. All geometry unchanged.','lights':[],'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
a=Vector((d['B']['footXYZ'][0]-d['A']['footXYZ'][0],d['B']['footXYZ'][2]-d['A']['footXYZ'][2]));a.normalize();inland=Vector((-a.y,a.x));L=[o for o in s.objects if o.type=='LIGHT' and o.name.startswith('1712 inferred')];assert len(L)==2,[l.name for l in L]
def render(q,lab):
 c.location=w(q['xyz']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(q['label']+'-'+lab+'.png'));start=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':q['label']+'-'+lab,'seconds':time.time()-start});(O/'ab-optical-public.json').write_text(json.dumps(rep,indent=2))
s.cycles.samples=48;s.cycles.adaptive_threshold=.08;s.render.resolution_x=900;s.render.resolution_y=600;c.data.lens=24
for q in cams[:2]:render(q,'prior')
for n in ['A','B']:
 v=d[n];fx,fy,fz=v['footXYZ'];center=w([fx,np.mean(v['glassY']),fz]);l=min(L,key=lambda k:(k.location-center).length);assert (l.location-center).length<.5;old=list(l.location)
 l.location=w([fx+.16*inland.x,v['glassY'][0]-.10,fz+.16*inland.y]);l.data.type='AREA';l.data.shape='DISK';l.data.size=.14;l.data.spread=math.radians(130);l.data.energy=180.;l.rotation_euler=w([inland.x*.26,-.96,inland.y*.26]).to_track_quat('-Z','Y').to_euler();rep['lights'].append({'name':l.name,'old':old,'new':list(l.location),'visualEnergy':l.data.energy})
for q in cams[:2]:render(q,'optical')
bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-night-ab-optical-1750.blend'))
