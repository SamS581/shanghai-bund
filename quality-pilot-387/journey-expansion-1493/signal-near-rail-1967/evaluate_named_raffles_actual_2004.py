"""Fixed whole-photo independent pair source masks, separate sky context and actual raw proofs."""
import sys,json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
D=json.load((P/'named-raffles-narrow-source-roi-private.json').open());g=D['gates'];rows=[int(x) for x in sys.argv[1:]] or [72,85];out=[]
def mask(polys):
 im=Image.new('L',(1100,700));d=ImageDraw.Draw(im)
 for p in polys:d.polygon([tuple(x) for x in p],fill=255)
 return np.asarray(im.resize((880,560),Image.Resampling.NEAREST))>0
for i in rows:
 src=Image.open(R/f'original-corridor-middle-pudong-{i}-holdout-source-private.jpg').convert('RGB').resize((880,560),Image.Resampling.LANCZOS);base=Image.open(P/f'CP1308-q{i}-actual.png').convert('RGB');actual=Image.open(P/f'named-raffles-q{i}-actual-private.png').convert('RGB')
 a,b,c=[np.asarray(x,dtype=float)/255 for x in (src,base,actual)];assert a.shape==b.shape==c.shape==(560,880,3)
 q=D['rows'][str(i)];x0,y0,x1,y1=q['context'];box=[int(x*.8) for x in (x0,y0,x1,y1)]
 masks={'upper':mask(q['upper']),'sky':mask(q['sky']),'context':mask([[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]])}
 metrics={k:{'pixels':int(m.sum()),'priorMAE':float(abs(a-b)[m].mean()),'actualMAE':float(abs(a-c)[m].mean()),'pairChange':float(abs(b-c)[m].mean())}for k,m in masks.items()}
 metrics['upperUnrelatedPairChange']=float(abs(b-c)[:190].mean());metrics['outOfContextChangedPixels']=int((np.max(abs(b-c),axis=-1)[~masks['context']]>.08).sum())
 u=metrics['upper'];v=metrics['context'];k=metrics['sky'];pass_=u['actualMAE']<=g['perViewUpperRelativeMax']*u['priorMAE'] and v['actualMAE']<=g['contextRelativeMax']*v['priorMAE'] and k['actualMAE']<=k['priorMAE']+g['skyAbsoluteMAEIncreaseMax'] and metrics['upperUnrelatedPairChange']<=g['unchangedUpperRegionMAE']
 rec=dict(row=i,metrics=metrics,perViewPass=bool(pass_));out.append(rec);print(rec,flush=True)
 sheet=Image.new('RGB',(1320,560),'#222');d=ImageDraw.Draw(sheet)
 x0,y0,x1,y1=box;crop=(x0-20,y0-20,x1+20,y1+20)
 for n,(im,title) in enumerate(((src,'reserved actual source'),(base,'CP1308 actual'),(actual,'named twin actual'))):
  X=n*440;sheet.paste(im.resize((440,280)),(X,20));d.text((X+4,2),f'{i} {title}',fill='white');z=im.crop(crop);z=z.resize((z.width*2,z.height*2),Image.Resampling.NEAREST);sheet.paste(z,(X,306))
 sheet.save(P/f'named-raffles-q{i}-comparison-private.jpg',quality=94);(P/f'named-raffles-q{i}-metrics-private.json').write_text(json.dumps(rec,indent=2))
if len(out)==2:
 p=sum(q['metrics']['upper']['priorMAE']*q['metrics']['upper']['pixels'] for q in out);a=sum(q['metrics']['upper']['actualMAE']*q['metrics']['upper']['pixels']for q in out)
 pair=all(q['perViewPass'] for q in out) and a<=g['pairUpperRelativeMax']*p
 (P/'named-raffles-pair-metrics-private.json').write_text(json.dumps(dict(views=out,weightedUpperRelative=a/p,passPair=bool(pair)),indent=2));print('pair pass',pair,a/p)
