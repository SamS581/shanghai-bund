"""Rebuild day/night lighting from the SAME selected CP847 local geometry.
Reuse deterministic prior material/source projection scripts, stopping
before any old test rendering. New observed stair source radiance is
approximated as physically shaded albedo in alternate lighting modes.
"""
import bpy,sys
from pathlib import Path
P=Path.cwd()/'quality-pilot-387';J=P/'journey-expansion-1493';O=J/'signal-unified-modes-1708';O.mkdir(exist_ok=True)
mode=sys.argv[sys.argv.index('--')+1];assert mode in ['day','night']
def stage(filename,split,replace):
 s=(P/filename).read_text();assert split in s;s=s.split(split,1)[0]
 for a,b in replace:
  assert a in s,a;s=s.replace(a,b)
 scope={'__name__':'__main__'};exec(compile(s,filename,'exec'),scope)
stage('render_signal_lighting_modes_1693.py','bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile',[
 ("O=J/'signal-time-of-day-1693'","O=J/'signal-unified-modes-1708'"),
 ("'1651 source'))","'1651 source','1704 source-supported'))")
])
stage('refine_signal_lighting_modes_1694.py',';bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile',[
 ("O=J/'signal-time-of-day-refine-1694'","O=J/'signal-unified-modes-1708'")
])
if mode=='day':
 stage('render_signal_native_day_1706.py',';bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile',[
  ("(O/'native-day-render-public.json')","(J/'signal-unified-modes-1708/day-native-setup-public.json')")
 ])
else:
 stage('render_signal_native_night_1695.py',';bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile',[
  ("(O/'native-night-render-public.json')","(J/'signal-unified-modes-1708/night-native-setup-public.json')")
 ])
 stage('refine_signal_night_fallback_1701.py',';bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile',[])
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-unified-{mode}-1708.blend'))
