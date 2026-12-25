"""Actual candidate-only stair material paired with prior 824 cameras.
Same holdout mask and on-route dusk/night views. Other geometry exactly
the existing 824+826 with separately staged activity for walking views."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';q=p/'north-stair-833-actual';q.mkdir(exist_ok=True)
(q/'case-private.json').write_bytes((p/'north-plaza-820-actual/case-private.json').read_bytes())
s=(p/'render_north_plaza_820.py').read_text().replace('north-plaza-820-actual','north-stair-833-actual')
s=s.replace("o.name.startswith('819 ')","o.name.startswith(('819 ','824 ','826 ','835 '))")
exec(compile(s,'north_stair_833','exec'))
