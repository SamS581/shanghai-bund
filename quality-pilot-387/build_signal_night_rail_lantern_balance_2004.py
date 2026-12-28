"""Reversible appearance-only contrast trial for actual modeled scenic
promenade lantern positions. Soften overbright near fixtures and reinforce
under-lit farther rail lanterns, without changing geometry, sky, color hue,
light positions or inferred beam directions. No measured photometry claim."""
import bpy
from pathlib import Path
import runpy

def build():
    p=Path.cwd()/'quality-pilot-387/build_signal_night_fixture_pool_softening_2004.py';a=runpy.run_path(str(p))['build']();out=[]
    for o in bpy.context.scene.objects:
        if o.type!='LIGHT' or o.hide_render or o.data.type!='POINT':continue
        d=o.data
        if o.name.startswith('1894 inferred warm rail lantern'):
            old=(d.energy,d.shadow_soft_size);d.energy*=2.6;d.shadow_soft_size=max(.35,d.shadow_soft_size);out.append((o.name,old[0],d.energy,old[1],d.shadow_soft_size))
        elif o.name.startswith('1807 bounded visual mast illumination'):
            old=(d.energy,d.shadow_soft_size);d.shadow_soft_size=max(.55,d.shadow_soft_size);out.append((o.name,old[0],d.energy,old[1],d.shadow_soft_size))
    assert len(out)>=4
    return dict(nearSoftening=a,railAndMastEdits=out,geometryChanged=False,limits='Appearance balance only. Inferred existing lighting, not surveyed photometry or actual luminaire specifications.')
