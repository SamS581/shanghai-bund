"""Experimental physically modeled leaf density in further observed
northern core neighborhoods. Apply after 765, preserve outer trees."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'apply_central_leaf_shell_753.py').read_text().replace('central-canopy-739','north-canopy-606').replace('753','775')
exec(compile(src,'north_leaf_density_775','exec'))
