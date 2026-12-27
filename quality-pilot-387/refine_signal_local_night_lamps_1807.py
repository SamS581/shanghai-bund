"""Physical illumination from measured visual mast fixtures at night; approximate light output."""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-local-night-lights-1807';O.mkdir(exist_ok=True);s=bpy.context.scene;c=s.camera
a=json.load(open(J/'signal-south-stone-parapet-1767/parapet-lamp-fit-public.json'))['features'];b=json.load(open(J/'signal-south-parapet-next-1773/second-plinth-detail-public.json'))['features'];m=json.load(open(J/'signal-middle-plinth-1801/middle-plinth-fit-public.json'))['features'];base=np.array(a['base']['worldXYZ']);head=np.array(a['light_center']['worldXYZ']);offset=head-base
positions=[head,np.array(b['mastBase']['worldXYZ'])+offset,np.array(m['mastBase']['worldXYZ'])+offset];out={'limits':'Three local light sources tied to visual mast-head positions. Power and distribution are estimated visual lighting, not measured nighttime photometry. No change to static mesh geometry or sky exposure.','lights':[]}
for k,p in enumerate(positions):
 # Pale warm-white urban lamp; small radius area-like point lighting. Radiant power is a visual estimate.
 data=bpy.data.lights.new(f'1807 bounded visual mast illumination {k+1}',type='POINT');data.energy=110;data.color=(1.0,.88,.71);data.shadow_soft_size=.42;obj=bpy.data.objects.new(data.name,data);s.collection.objects.link(obj);obj.location=Vector((p[0]+.31,-p[2],p[1]+.02));out['lights'].append({'worldXYZ':p.tolist(),'estimatedPowerW':110,'sourceRadiusM':.42})
s.cycles.samples=48;s.cycles.adaptive_threshold=.12;s.render.filepath=str(O/'actual-night-eyeheight-private.png');t=time.time();bpy.ops.render.render(write_still=True);out['actualRenderSeconds']=time.time()-t;(O/'local-night-light-public.json').write_text(json.dumps(out,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-night-local-mast-lights-1807.blend'))
