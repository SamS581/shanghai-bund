"""Reproducible integrated physical-scene WIP on existing full-route
724 base. Combines prior validated source-anchored central landscaping,
anonymous scene activity and selected physical geometry/appearance trials.
Optional north components are staged only for separately named tests.
No private assets embedded in repository; resolve through authorized archive.
"""
from pathlib import Path
import os
p=Path.cwd()/'quality-pilot-387'
selected=[
 'apply_central_street_733.py','apply_warm_street_pools_744.py',
 'apply_central_topiary_743.py','apply_garden_seat_751.py',
 'apply_low_planting_756.py','apply_inner_street_trees_759.py',
 'apply_rear_garden_guard_760.py','apply_verified_road_lamps_761.py',
 'add_central_canopy_706.py','apply_central_leaf_shell_753.py',
 'apply_anonymous_seated_crowd_773.py','apply_crowd_diversity_779.py',
 'apply_white_day_777.py','apply_white_day_781.py','apply_white_night_783.py',
 'apply_white_class_material_787.py','compose_russo_803.py',
 'apply_west_roof_cap_809.py']
# Traffic outside central zone and north geometry/crowd remain candidate
# until respective scene tests pass. Use explicit environment opt-in.
if os.environ.get('BUND_WIP_ROUTE_TRAFFIC')=='1':selected.append('extend_road_traffic_821.py')
if os.environ.get('BUND_WIP_NORTH_TERRACE')=='1':selected.extend(['refine_north_plaza_824.py','apply_north_plaza_lamps_826.py','add_north_stair_visitors_822.py'])
if os.environ.get('BUND_WIP_NORTH_FOLIAGE')=='810':selected.append('apply_north_carved_leaves_810.py')
for fname in selected:
 print('827 applying',fname,flush=True);exec(compile((p/fname).read_text(),fname,'exec'),{'__name__':'__main__'})
print('827 completed',len(selected),'physical additions',flush=True)
