"""Matched 774/780 walking-eye view with actual licensed historic daytime
facade radiance, physical fallback. 779 standing diversification separate."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'render_integrated_central_774.py').read_text().replace('central-integrated-774-actual','central-day-782-actual')
exec(compile(src,'central_day_782','exec'))
