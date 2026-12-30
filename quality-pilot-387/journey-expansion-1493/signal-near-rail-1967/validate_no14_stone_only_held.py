"""Separate frozen stone-only source gate, exclude q85 actual and add new source held
photos. Old glazing/trim untouched."""
import hashlib,json,numpy as np
from pathlib import Path
from PIL import Image
P=Path.cwd();assert hashlib.sha256((P/'no14-stone-only-dusk-candidate-private.png').read_bytes()).hexdigest()=='5776c8a1a1717c6e3f9b6aaa058f32d344baf689df8b85cd56788c4c719ced60'
assert hashlib.sha256((P/'no14-stone-only-training-frozen-private.json').read_bytes()).hexdigest()=='a4e821e89acdbdbce417c3708300673df644cb8d871c7a2afd33de8e5c475bb8'
prefix=(P/'prepare_no14_direct_dusk_source.py').read_text().split("col,gate,rows=sample('train')")[0];exec(compile(prefix,'prepare_no14_direct_dusk_source.py','exec'))
E=np.load(P/'no14-stone-only-native-mask-private.npz');assert np.array_equal(E['Y'],Y)and np.array_equal(E['X'],X);keep=E['keep'];new=np.asarray(Image.open(P/'no14-stone-only-dusk-candidate-private.png').convert('RGBA'),float)/255;prior=np.asarray(Image.open(P/'no14-prior-inferred-dusk-transfer-712-rgba.png').convert('RGBA').resize((W,H),Image.Resampling.LANCZOS),float)/255
original_col,original_gate,original_rows=sample('holdout');# Original source-held q85 excluded; q92/95 fixed independently before actual.
qprefix=prefix.replace("f'west-no14-heritage-{role}-cameras-private.json'","f'west-no14-fresh-{role}-cameras-private.json'")
exec(compile(qprefix,'prepare_no14_direct_dusk_source.py','exec'));cc,gg,rr=sample('holdout')
col=np.concatenate([original_col,cc]);gate=np.concatenate([original_gate,gg]);rows=original_rows+rr
out=[];allold=[];allnew=[]
for row,co,ga in zip(rows,col,gate):
 if row==85:continue
 m=keep&ga&(prior[Y,X,3]>.5);a=np.mean(abs(co[m]-prior[Y[m],X[m],:3]),axis=1);b=np.mean(abs(co[m]-new[Y[m],X[m],:3]),axis=1)
 r=dict(row=row,comparedTexels=int(m.sum()),priorMAE=float(a.mean())if len(a)else None,stoneMAE=float(b.mean())if len(b)else None);out.append(r);print(r,flush=True)
 if len(a)>=1000:allold.extend(a);allnew.extend(b)
G=json.load((P/'no14-stone-only-training-frozen-private.json').open())['gates'];qualified=[r for r in out if r['comparedTexels']>=G['minComparedPerView']]
passed=len(qualified)>=G['minHeldViews']and all(r['stoneMAE']<=G['perViewRelativeMax']*r['priorMAE']for r in qualified)and np.mean(allnew)<=G['pooledRelativeMax']*np.mean(allold)
report=dict(views=out,qualifiedViews=len(qualified),pooledCompared=len(allold),priorMAE=float(np.mean(allold)),stoneMAE=float(np.mean(allnew)),passSourceAppearance=bool(passed),limits='Stone-only source appearance at strict native opening clearance; q85 excluded. Fresh q99/q107 source color test added after frozen mask. Does not establish actual perceived improvement.')
(P/'no14-stone-only-held-validation-private.json').write_text(json.dumps(report,indent=2));print(report)
