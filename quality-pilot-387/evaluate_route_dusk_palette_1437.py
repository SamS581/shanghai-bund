"""Fixed static appearance and novel walking actual comparisons for
route-wide physical paving. No candidate-dependent mask or fit."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-native-joints-1399');r=p/'holdout-1408';d=p/'actual-1437';Q={q['case']:q for q in json.load(open(r/'cases-private.json'))};keys=list(Q)+['walk-north-day','walk-central-dusk','walk-south-night','walk-plaza-day'];rows=[];imgs=[]
def grain(A,M):
 Y=A@np.array([.2126,.7152,.0722]);sm=cv2.GaussianBlur(Y,(0,0),1.5);rel=Y/np.maximum(sm,.08)-1;q=cv2.erode(M.astype('u1'),np.ones((9,9),'u1'))>0;return float(np.std(rel[q])) if q.sum()>100 else None
for k in keys:
 base=d/(k+'-off-oidn.png');opts=[v for v in ('bands','variation','calibrated') if (d/(k+'-'+v+'-oidn.png')).exists()]
 if not base.exists() or not opts:continue
 v=opts[-1];A=[np.asarray(Image.open(d/(k+'-'+x+'-oidn.png')).convert('RGB'),'f4')/255 for x in ['off']+opts];row={'case':k,'actual':True,'walkingEye':k not in Q,'variants':opts}
 if k in Q:
  ref=Image.open(r/(k+'-ref-private.png')).convert('RGB');R=np.asarray(ref,'f4')/255;M=np.asarray(Image.open(r/(k+'-mask.png')).convert('L'))>0;assert M.sum()>1000 and R.shape==A[0].shape
  refgrain=grain(R,M);scores={}
  for key,z in zip(['off']+opts,A):scores[key]={'staticMAE':float(abs(z[M]-R[M]).mean()),'sourceRelativeHighpassRMS':grain(z,M),'sourceGrainError':abs(grain(z,M)-refgrain),'meanRGB':z[M].mean(0).tolist()}
  row.update({'fixedStaticGroundPixels':int(M.sum()),'actualSourceRelativeHighpassRMS':refgrain,'scores':scores,'bestCandidateRGBReductionPct':100*(1-min(scores[x]['staticMAE'] for x in opts)/scores['off']['staticMAE'])});ims=[ref,Image.fromarray(np.uint8(A[0]*255+.5)),Image.fromarray(np.uint8(A[-1]*255+.5))];labs=['actual reserved source','prior physical',v+' physical']
 else:
  row['meanAbsChange']=float(abs(A[-1]-A[0]).mean());ims=[Image.fromarray(np.uint8(z*255+.5)) for z in [A[0],A[-1]]];labs=['prior walk',v+' physical walk']
 imgs.append((k,ims,labs));rows.append(row);print(row,flush=True)
proof=Image.new('RGB',(1536,max(1,len(imgs))*370),'#222');dr=ImageDraw.Draw(proof)
for i,(k,ims,labs) in enumerate(imgs):
 for j,(im,lab) in enumerate(zip(ims,labs)):
  im.thumbnail((512,345));proof.paste(im,(512*j,370*i));dr.text((512*j+4,370*i+347),k+' '+lab,fill='white')
proof.save(d/'route-material-comparison-1437-private.jpg',quality=94);(d/'evaluation-1437-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual physical rendered fixed whole source appearance reserves and translated walking-eyes. Variant independent static mask, texture grain and pixel RGB scores; scene realism not established by either metric alone.'},indent=2))
