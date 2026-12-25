"""Select fixed broad night urban illumination after actual multi-view tests.
Area strips are an inferred illumination model, not modeled street luminaires.
They are disabled and hidden in other lighting modes."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);rows=[]
for zz in np.arange(E[0,0]-12,E[-1,0]+25,24):
 xx=float(np.interp(zz,E[:,0],E[:,1]));yy=gy(xx,zz)
 d=bpy.data.lights.new('579 inferred urban facade spill','AREA');d.shape='RECTANGLE';d.size=15;d.size_y=5;d.color=(1.,.78,.55);d.energy=0.
 a=bpy.data.objects.new(d.name,d);s.collection.objects.link(a);a.location=Vector((xx-20,-zz,yy+8.));target=Vector((xx,-zz,yy+.9));a.rotation_euler=(target-a.location).to_track_quat('-Z','Y').to_euler();a.hide_render=True;a['night_energy_inferred']=700.
 rows.append({'worldStationZ':float(zz),'powerW':700.})
(p/'urban-spill-573-actual/selected-light-report.json').write_text(json.dumps({'stationaryAreaLights':len(rows),'energyWEach':700,'limits':'Inferred broad illumination from west side, validated at four stations visually, no absolute photometry or actual fixtures inferred. Night-only mode hook.'},indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-579-stone-night-candidate.blend'))
