"""Matched 774 daytime walking-eye view with inferred static detail on white
facade. Optional anonymous standing visitors diversification. Dusk and night
not changed by the facade material switch."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'render_integrated_central_774.py').read_text().replace('central-integrated-774-actual','central-day-780-actual')
exec(compile(src,'central_day_780','exec'))
