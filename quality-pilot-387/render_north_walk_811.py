"""Same translated north eye views, now using 810 source-carved material.
No source-photo fit at eye height. Candidate uses the same physical base.
"""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'render_north_walk_805.py').read_text()
src=src.replace('north-walk-805-actual','north-walk-811-actual').replace("('base','physical')","('base','physical','carved')").replace("'789 actual support'))","'789 actual support','810 actual support'))")
exec(compile(src,'north_walk_811','exec'))
