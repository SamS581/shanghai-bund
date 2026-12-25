"""Matched 774 walking-eye night with actual licensed 2024 white frontage
and separate source-based west sky haze. No camera change. Optional novel
sky flag keeps baseline comparison reproducible; sky has approximate
non-contemporaneous exposures, not measured full-sphere photometry."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'render_integrated_central_774.py').read_text().replace('central-integrated-774-actual','central-night-785-actual')
src=src.replace("sky=set_route_sky_766(z,mode,True);proxy=None;restore=[]","sky=set_route_sky_766(z,mode,True);proxy=None;restore=[]\n if mode=='night':\n  primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');primary.image=bpy.data.images.load(str(p/'night-west-783/night-sky-west-786.png'),check_existing=True);sky={'mode':'night','sourceWestHaze786':True,'limits':'Separate observed directional sky estimates; exposures not simultaneous.'}")
exec(compile(src,'central_night_785','exec'))
