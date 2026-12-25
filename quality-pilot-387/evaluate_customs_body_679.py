"""Actual whole-panorama independent fixed measured-window-plane ROI tests,
with optional manually defined reference-only facade visibility masks."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/customs-main-holdouts-667');cases=json.load(open(p/'cases-private.json'));rows=[];o=Image.new('RGB',(1050,630),'#202020');d=ImageDraw.Draw(o)
for i,q in enumerate(cases):
 k=q['key'];files=[p/(k+'-ref.png'),p/'candidate'/(k+'-oidn.png'),p/'body679'/(k+'-oidn.png')];A=[np.asarray(Image.open(z).convert('RGB'),dtype='f4')/255 for z in files];mask=np.asarray(Image.open(p/(k+'-roi.png')))>127
 masks={'fixedWindowPlaneROI':mask}
 if (p/(k+'-visible-mask.png')).exists():masks['referenceVisibleArchitecture']=mask&(np.asarray(Image.open(p/(k+'-visible-mask.png')).convert('L'))>127)
 for lab,m in masks.items():
  e=[float(np.mean(abs(a[m]-A[0][m]))) for a in A[1:]];rows.append(dict(case=k,region=lab,pixels=int(m.sum()),baselineRGBMAE=e[0],candidateRGBMAE=e[1],relativeReduction=1-e[1]/e[0]))
 y,x=np.where(mask);box=(max(0,int(x.min())-18),max(0,int(y.min())-25),min(512,int(x.max())+18),min(512,int(y.max())+25))
 for j,(f,lab) in enumerate(zip(files,['Independent actual photo','Partial measured facade','Full measured body'])):
  im=Image.open(f).convert('RGB').crop(box);im.thumbnail((350,190));o.paste(im,(350*j+(350-im.width)//2,i*210+19));d.text((350*j+5,i*210+3),lab+' '+k,fill='white')
o.save(p/'body679-comparison-private.jpg',quality=94);(p/'body679-evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Fixed same-camera whole-photo holdouts and exact measured plane ROI. Mask includes actual foreground occlusions unless reference-only visible mask supplied. No holdout fit.'},indent=2));print(json.dumps(rows,indent=2))
