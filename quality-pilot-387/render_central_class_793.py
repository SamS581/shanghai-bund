"""Actual 640px paired day/night eye-height class-material comparison.
Same camera/geometry and crowd as 782/785, changes only source-class atlas
to avoid blurred photographic window edges on physical stone."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'render_integrated_central_774.py').read_text().replace('central-integrated-774-actual','central-class-793-actual')
src=src.replace("sky=set_route_sky_766(z,mode,True);proxy=None;restore=[]","sky=set_route_sky_766(z,mode,True);proxy=None;restore=[]\n if mode=='night':\n  primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');primary.image=bpy.data.images.load(str(p/'night-west-783/night-sky-west-786.png'),check_existing=True);sky={'mode':'night','sourceWestHaze786':True}")
exec(compile(src,'central_class_793','exec'))
