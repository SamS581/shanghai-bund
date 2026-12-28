"""Targeted night-light trial, source reference broad uncalibrated appearance.
The upper deck's inferred nearby artificial area pool is much brighter than
nearby actual reference pavement. Keep sky and lower-city lighting unchanged;
reduce only that modeled pool and its emitting area. No measured photometry claim."""
import bpy,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;o=s.objects['1693 inferred nearby promenade pool'];d=o.data;assert d.type=='AREA'
old={'energyW':float(d.energy),'sizeM':float(d.size),'shape':d.shape,'color':list(d.color)}
d.energy=120.;d.size=min(float(d.size),.85)
(O/'night-promenade-pool-trial-public.json').write_text(json.dumps({'limits':'Targeted visual trial only; actual nearby night photos not same camera/calibrated exposure. Existing inferred model light reduced, other lights/world unchanged.','prior':old,'trial':{'energyW':float(d.energy),'sizeM':float(d.size),'shape':d.shape}},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-night-lower-plaza-pool-1994-trial.blend'))
