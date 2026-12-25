"""Bounded lighting variant guided by actual training-only street-surface
colors. No geometry, source photos or original asphalt albedo are changed;
real warm dusk road lighting inferred, not a calibrated lamp survey.
"""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/central-road-728';r=json.load(open(p/'street-patch-color-744-private.json'));rows=[]
for l in bpy.data.lights:
 if not l.name.startswith('733 inferred street pool'):continue
 old=tuple(l.color);l.color=(1.,.56,.27);l.size=4.8;l['dusk']=2100.;l['night']=2700.;rows.append({'light':l.name,'oldColor':old,'newColor':list(l.color),'duskPower':l['dusk'],'nightPower':l['night']})
(p/'street-light-744-public.json').write_text(json.dumps({'sourceMedianRGB':r['medianSourceRGB'],'trainingSampleCount':r['sampleCount'],'inferredLightVariants':rows,'limits':'Source patches mix asphalt and white paint, no physically calibrated lux. Warm lighting only, static scene geometry unchanged.'},indent=2));print('744',len(rows),'warmer street pools',flush=True)
