"""Numerical and visual evaluation on all completed whole-photo holdout pairs.
Use prior fixed skyline mask and same camera. No retuning based on these
withheld photos. Render-derived comparisons private to the owner."""
import json,numpy as np,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFilter
p=Path('quality-pilot-387/mode-holdout-455');mode=sys.argv[1];d=Path('private-'+mode+'-holdout');m=json.load(open(d/'manifest.json'));rows=[q for q in m['views'] if q['role']=='holdout'];results=[];panels=[]
for i,q in enumerate(rows):
 label=f'{mode}-held-{i:02d}';b=p/mode/'baseline'/(label+'.png');c=p/mode/'candidate'/(label+'.png')
 if not b.exists() or not c.exists():continue
 B=Image.open(b).convert('RGB');C=Image.open(c).convert('RGB');assert B.size==C.size
 root=d/'holdout';name=q['name'];ref=Image.open(root/'images'/name).convert('RGB').resize(B.size,Image.Resampling.LANCZOS);maskfile=root/'masks'/(name+'.png')
 if not maskfile.exists():maskfile=root/'masks'/(Path(name).stem+'.png')
 ma=Image.open(maskfile).convert('L').resize(B.size,Image.Resampling.BOX);g=np.asarray(ma)>192;g=np.asarray(Image.fromarray(g.astype('u1')*255).filter(ImageFilter.MinFilter(3)))>127;assert g.sum()>20
 a=np.asarray(ref,float)/255;b0=np.asarray(B,float)/255;c0=np.asarray(C,float)/255
 err0=float(abs(b0-a)[g].mean());err1=float(abs(c0-a)[g].mean())
 results.append({'case':label,'staticSkylineMaskPixels':int(g.sum()),'baselineMAE':err0,'candidateMAE':err1,'relativeChange':(err1-err0)/err0})
 ys,xs=np.where(g);x0=max(0,int(xs.min())-10);x1=min(B.width,int(xs.max())+11);y0=max(0,int(ys.min())-10);y1=min(B.height,int(ys.max())+11)
 masked=np.asarray(ref).copy();masked[np.asarray(ma)<128]=13
 # Actual reference crop contains only masked city pixels. Other two columns
 # are actual physical scene renders, not original photography.
 panels.append((label,[Image.fromarray(masked).crop((x0,y0,x1,y1)),B.crop((x0,y0,x1,y1)),C.crop((x0,y0,x1,y1))]))
if not results:raise RuntimeError('No completed pairs')
R={'mode':mode,'pairs':results,'meanBaselineMAE':float(np.mean([r['baselineMAE'] for r in results])),'meanCandidateMAE':float(np.mean([r['candidateMAE'] for r in results])),'limits':'Frozen entire held-out photo mask, exact pinhole render, MAE affected by illumination/weather; not an overall photoreal score. Reference pixels masked to static skyline.'};(p/mode/'evaluation.json').write_text(json.dumps(R,indent=2));print(R)
out=Image.new('RGB',(3*420,len(panels)*200+24),'white');draw=ImageDraw.Draw(out)
for k,t in enumerate(['Actual masked holdout','Baseline public source','Additional actual owner sources']):draw.text((k*420+6,5),t,fill='black')
for i,(label,ps) in enumerate(panels):
 for k,a in enumerate(ps):
  a.thumbnail((414,170));out.paste(a,(k*420+(420-a.width)//2,24+200*i+(170-a.height)//2))
 draw.text((6,24+200*i+173),label,fill='black')
out.save(p/mode/'holdout-comparison.jpg',quality=93)
