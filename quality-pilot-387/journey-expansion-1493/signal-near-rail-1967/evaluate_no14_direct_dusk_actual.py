"""Actual matched prior/candidate source comparison on the frozen native strict
source regions. No post hoc masks, no source tuning."""
import json,sys,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
P=Path.cwd();D=json.load((P/'no14-actual-roi-frozen-private.json').open());G=D['gates'];rows=[int(x)for x in sys.argv[1:]] or [85,92];out=[]
for row in rows:
 src=Image.open(P/f'west-no14-heritage-{row}-holdout-private.jpg').convert('RGB').resize((840,600),Image.Resampling.LANCZOS);prior=Image.open(P/f'no14-prior-q{row}-actual-private.png').convert('RGB');actual=Image.open(P/f'no14-candidate-q{row}-actual-private.png').convert('RGB');a,b,c=[np.asarray(x,float)/255 for x in (src,prior,actual)];assert a.shape==b.shape==c.shape==(600,840,3)
 M={k:np.asarray(Image.open(P/f'no14-q{row}-{k}-roi-private.png'))>0 for k in ['supported','context','unrelated']}
 A=json.load((P/f'no14-prior-q{row}-actual-audit-private.json').open());B=json.load((P/f'no14-candidate-q{row}-actual-audit-private.json').open());assert A['camera']==B['camera'] and A['sceneObjects']==B['sceneObjects'] and A['scope']==B['scope'] and B['noGeometryOrLightChanges']
 metrics={k:dict(count=int(m.sum()),priorMAE=float(abs(a-b)[m].mean()),candidateMAE=float(abs(a-c)[m].mean()),pairDifference=float(abs(b-c)[m].mean()))for k,m in M.items()}
 outside=int((np.max(abs(b-c),axis=-1)[~M['context']]>.08).sum());u=metrics['supported'];v=metrics['context'];z=metrics['unrelated'];passed=u['candidateMAE']<=G['perViewMaxRelativeMAE']*u['priorMAE'] and v['candidateMAE']<=G['contextMaxRelativeMAE']*v['priorMAE'] and z['pairDifference']<=G['unrelatedMeanPairChangeMax'] and outside<=G['maxChangedAbove08OutsideContext']
 rec=dict(row=row,metrics=metrics,changedAbove08OutsideContext=outside,passFixedActual=bool(passed),sameCameraAndScope=True);out.append(rec);print(rec,flush=True)
 y,x=np.where(M['context']);box=(max(0,int(x.min()-10)),max(0,int(y.min()-10)),min(840,int(x.max()+11)),min(600,int(y.max()+11)))
 sheet=Image.new('RGB',(1260,650),'#222');d=ImageDraw.Draw(sheet)
 for i,(im,title) in enumerate(((src,'actual source'),(prior,'native inferred prior actual'),(actual,'direct dusk actual'))):
  X=i*420;sheet.paste(im.resize((420,300)),(X,20));d.text((X+4,2),title,fill='white');z=im.crop(box);z.thumbnail((420,315));sheet.paste(z,(X+(420-z.width)//2,325))
 sheet.save(P/f'no14-q{row}-actual-comparison-private.jpg',quality=94);(P/f'no14-q{row}-actual-metrics-private.json').write_text(json.dumps(rec,indent=2))
if len(out)==2:
 p=sum(q['metrics']['supported']['priorMAE']*q['metrics']['supported']['count']for q in out);a=sum(q['metrics']['supported']['candidateMAE']*q['metrics']['supported']['count']for q in out);passed=all(q['passFixedActual']for q in out)and a<=G['pairedMaxRelativeMAE']*p
 (P/'no14-paired-actual-metrics-private.json').write_text(json.dumps(dict(views=out,relativeSupportedMAE=a/p,passActualPair=bool(passed)),indent=2))
 print('paired',a/p,passed)
