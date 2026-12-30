"""Frozen direct source appearance compared to exact old inferred dusk atlas
on same actual depth/semantic visible held texels. No fitting or source mask tuning."""
import hashlib,json,numpy as np
from pathlib import Path
from PIL import Image
P=Path.cwd();assert hashlib.sha256((P/'no14-direct-observed-dusk-candidate-private.png').read_bytes()).hexdigest()=='0d032e5961c970922408d3f1500b3834b5a7cc8b462626f5af0ea49968cb9aa9'
assert hashlib.sha256((P/'no14-direct-dusk-training-frozen-private.json').read_bytes()).hexdigest()=='7fb1f0a8701700c17df3f3a0d532d55a56f8c08c06c2fb4a15a1dfd11d484930'
# Recompute only exact static native world mapping, not training texture.
prefix=(P/'prepare_no14_direct_dusk_source.py').read_text().split("col,gate,rows=sample('train')")[0];exec(compile(prefix,'prepare_no14_direct_dusk_source.py','exec'))
E=np.load(P/'no14-direct-dusk-native-world-private.npz');assert np.array_equal(E['Y'],Y) and np.array_equal(E['X'],X) and np.max(abs(E['points']-points))<1e-8
keep=E['keep'];new=np.asarray(Image.open(P/'no14-direct-observed-dusk-candidate-private.png').convert('RGBA'),float)/255;prior=np.asarray(Image.open(P/'no14-prior-inferred-dusk-transfer-712-rgba.png').convert('RGBA').resize((W,H),Image.Resampling.LANCZOS),float)/255
assert new.shape==prior.shape
col,gate,rows=sample('holdout');out=[];allold=[];allnew=[]
for row,c,g in zip(rows,col,gate):
 m=keep&g&(prior[Y,X,3]>.5);extra=keep&g&(prior[Y,X,3]<=.5)
 olderr=np.mean(abs(c[m]-prior[Y[m],X[m],:3]),axis=1);newerr=np.mean(abs(c[m]-new[Y[m],X[m],:3]),axis=1)
 allold.extend(olderr);allnew.extend(newerr)
 groupMetrics={}
 for k in (1,2,3,4):
  i=(E['groups'][m]==k)
  if i.any():groupMetrics[str(k)]={'count':int(i.sum()),'priorMAE':float(olderr[i].mean()),'directMAE':float(newerr[i].mean())}
 r=dict(row=row,comparedTexels=int(m.sum()),extraStrictCoverage=int(extra.sum()),priorMAE=float(olderr.mean())if len(olderr)else None,directMAE=float(newerr.mean())if len(newerr)else None,byMaterial=groupMetrics);out.append(r);print(r,flush=True)
G=json.load((P/'no14-direct-dusk-training-frozen-private.json').open())['gate'];passed=len(out)>=G['minimumComparedHeldViews']and all(r['comparedTexels']>=G['minHeldOverlapTexelsPerView']and r['directMAE']<=G['maxPerViewRelativeMAE']*r['priorMAE']for r in out)and np.mean(allnew)<=G['maxPooledRelativeMAE']*np.mean(allold)
report=dict(views=out,pooledComparedTexels=len(allold),priorMAE=float(np.mean(allold)),directMAE=float(np.mean(allnew)),passSourceAppearance=bool(passed),limits='Actual held source appearance comparison to exact prior inferred dusk atlas raw color only. This does not establish physical albedo or renderer gain. Further actual matched/translated views required.')
(P/'no14-direct-dusk-held-validation-private.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
