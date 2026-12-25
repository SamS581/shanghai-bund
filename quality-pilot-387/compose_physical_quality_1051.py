"""Selected physical WIP after independent individual tests.
Keep optional failed/ambiguous facade and spire candidates out. No new
walkable space. Combined actual walking-eye regression is required."""
from pathlib import Path
import bpy,json
p=Path.cwd()/'quality-pilot-387'
def run(name):
 print('1051 applying',name,flush=True)
 exec(compile((p/name).read_text(),name,'exec'),{'__name__':'__main__'})
core=['apply_peace_rear_cap_978.py','apply_south_hotel_cap_1013.py',
'apply_north_night_native_964.py','replace_west_night_windows_947.py','apply_selected_night_986.py',
'apply_paving_delighting_969.py','apply_selected_paving_989.py','apply_peace_roof_native_1045.py']
for name in core:run(name)
(p/'composition-1051-public.json').write_text(json.dumps({'baseline':'959 precomposed WIP','selectedCore':core,'excluded':['1027 east body (mixed)','1036 south body (mixed)','994 southern spire (mixed)','1049 northern arch (pending texture and actual)','991 experimental crowd'],'limits':'Isolated candidates selected from individual independent tests, combined actual walkthrough views still required. No photoreal or playable release claim.'},indent=2))
