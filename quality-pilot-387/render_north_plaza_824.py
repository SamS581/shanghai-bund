"""Repeat reserved source and on-route walking views using refined
stair/guard and anonymous simulated visitors, with original model results
stored separately. Visitors excluded from source-camera holdout rendering."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';q=p/'north-plaza-824-actual';q.mkdir(exist_ok=True)
(q/'case-private.json').write_bytes((p/'north-plaza-820-actual/case-private.json').read_bytes())
s=(p/'render_north_plaza_820.py').read_text().replace('north-plaza-820-actual','north-plaza-824-actual')
s=s.replace("o.name.startswith('819 ')","o.name.startswith(('819 ','824 ','826 '))")
exec(compile(s,'north_plaza_824','exec'))
