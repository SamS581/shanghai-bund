"""Translated pedestrian-height northern foliage comparison, not a
source-camera screenshot. Fixed scene and radiometry; 765/775/789 foliage
is visible only in the candidate. No holdout photo or renderer-derived fit.
"""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_integrated_central_774.py').read_text()
src=src.replace('central-integrated-774-actual','north-walk-805-actual')
src=src.replace("cases=[(45,1.,'west','dusk'),(45,1.,'west','day'),(45,1.,'west','night'),(77,-1.,'west','dusk'),(45,-.7,'east','dusk')]","cases=[(-165,1.,'west','dusk'),(-165,1.,'west','day'),(-195,-1.,'west','night')]")
src=src.replace('x=float(np.interp(z,E[:,0],E[:,1]))+lat;','assert E[0,0]<=z<=E[-1,0];x=float(np.interp(z,E[:,0],E[:,1]))+lat;')
src=src.replace("target=np.array([-57,12,44] if z==45 else [-53,12,68])","target=np.array([-57,7,z-11])")
src=src.replace("name=f'eye-{z}-{head}-{mode}'","name=f'eye-{z}-{head}-{mode}'; variant=args[0] if args else 'base'; assert variant in ('base','physical'); name+='-'+variant")
src=src.replace("if args and name not in args:continue","if len(args)>1 and name.rsplit('-',1)[0] not in args[1:]:continue")
src=src.replace("for nm,hidden in crowd.items():bpy.data.objects[nm].hide_render=hidden","for nm,hidden in crowd.items():bpy.data.objects[nm].hide_render=hidden\n for o in bpy.data.objects:\n  if o.name.startswith(('765 actual support','775 actual support','789 actual support')):o.hide_render=variant=='base'")
src=src.replace("s.cycles.samples=20","s.cycles.samples=16")
src=src.replace("'case':name,'actual':True","'case':name,'variant':variant,'actual':True")
# Never substitute camera position against the real data.
exec(compile(src,'north_walk_805','exec'))
