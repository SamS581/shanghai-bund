"""Estimated urban nighttime fill on the full physical walk. Camera-visible
sky and actual skyline colors unchanged, only diffuse illumination and
fixture output varied. This is a photometric candidate, not a measured fit."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
s=(p/'render_fullroute_398.py').read_text().replace("name=f'route398-","name=f'urban402-").replace("benchmark-route398-report.json","benchmark-urban402-report.json").replace("lighting(mode)","lighting(mode)\n if mode=='night':\n  illum.inputs['Strength'].default_value=3.8\n  for lo in bpy.data.objects:\n   if lo.type=='LIGHT' and lo.name.startswith('lamp light external'):lo.data.energy=160").replace('scene.cycles.samples=20','scene.cycles.samples=32')
exec(compile(s,str(p/'render_fullroute_398.py'),'exec'))
