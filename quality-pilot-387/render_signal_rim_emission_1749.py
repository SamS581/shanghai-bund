"""Optical appearance trial: move the inferred warm sources below opaque opal shade, without changing fixture geometry or other lighting."""
import bpy,json,math,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-longitudinal-lamp-candidate';P=J/'signal-longitudinal-lamp-render-1743';O=J/'signal-rim-emission-selected-trial-1749';O.mkdir(exist_ok=True)
s=bpy.context.scene;c=s.camera
d=json.load(open(A/'additional-lantern-physical-public.json'));r=json.load(open(P/'night-additional-lantern-render-public.json'))
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
rep={'limitations':'Illustrative optical light transport correction to existing inferred lamp, not measured electrical power or exact luminaire photometry. Moves the existing approximate light toward the inland side of the lower shade rim and uses an area source, tests a reduced local pool after 920 visual W overexposed the walkway; geometry and all other lights unchanged.','lights':[],'actualViews':[]}
for n,v in d['candidates'].items():
 l=bpy.data.objects['1743 inferred '+n+' warm visual luminaire'];old=list(l.location);axes=list(d['candidates'].values());a=Vector((axes[1]['axisXZ'][0]-axes[0]['axisXZ'][0],axes[1]['axisXZ'][1]-axes[0]['axisXZ'][1]));a.normalize();inland=Vector((-a.y,a.x));l.location=w([v['axisXZ'][0]+.16*inland.x,v['lowerRimY']-.10,v['axisXZ'][1]+.16*inland.y]);l.data.type='AREA';l.data.shape='DISK';l.data.size=.14;l.data.spread=math.radians(130);l.data.energy=180.;l.rotation_euler=w([inland.x*.26,-.96,inland.y*.26]).to_track_quat('-Z','Y').to_euler()
 rep['lights'].append({'name':n,'old':old,'new':list(l.location),'visualEnergy':l.data.energy})
for q in r['actualViews']:
 if not q['label'].endswith('candidate'):continue
 c.location=w(q['C']);c.rotation_euler=(w(q['T'])-c.location).to_track_quat('-Z','Y').to_euler()
 s.cycles.samples=48;s.render.filepath=str(O/(q['label']+'.png'));start=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':q['label'],'seconds':time.time()-start,'C':q['C'],'T':q['T']});(O/'downward-lamps-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-night-rim-emission-1749.blend'))
