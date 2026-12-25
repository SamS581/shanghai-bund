from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'audit_west_context_788.py').read_text().replace("d=p/'night-west-783'","d=p/'night-west-791';d.mkdir(exist_ok=True)").replace("a=json.load(open(d/'camera-784-private.json'));scale=.18","a=json.load(open(p/'commons-walk-572/customs-night-registration-658-private.json'));scale=.75")
exec(compile(src,'audit_791','exec'))
