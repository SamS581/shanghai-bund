"""Diversify optional 773 standing visitors with six separately licensed scan
templates. No position, orientation, or collision footprint changes."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/assets/hsrd-767/extra-776';D=json.load(open(p/'templates-776-public.json'))['templates'];wanted=[q['collection'] for q in D]
with bpy.data.libraries.load(str(p/'extra-scans-776.blend'),link=False) as (a,b):
 assert set(wanted)<=set(a.collections);b.collections=wanted
cols=dict(zip(wanted,b.collections));assert all(cols.values());rng=np.random.default_rng(779);people=sorted([o for o in bpy.data.objects if o.name.startswith('crowd CC0 773 optional standing')],key=lambda o:o.name);rng.shuffle(people);rows=[]
for i,o in enumerate(people[:len(people)//2]):
 c=cols[wanted[i%len(wanted)]];old=o.instance_collection.name;o.instance_collection=c;rows.append({'old':old,'new':c.name})
rep={'standingTotal':len(people),'reassigned':len(rows),'additionalTemplates':len(set(q['new'] for q in rows)),'source':'Digital Reality Lab HSRD-100 CC BY 4.0','limits':'Synthetic crowd. Same tested positions and orientations, six additional anonymous scan instances. No actual Bund pedestrian identity or likeness.'};(p/'crowd-diversity-779-public.json').write_text(json.dumps(rep,indent=2));print('779',rep,flush=True)
