from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
exec(compile((p/'apply_russo_body_796.py').read_text(),'apply_russo_body_796','exec'))
exec(compile((p/'refine_russo_stone_803.py').read_text(),'refine_russo_stone_803','exec'))
