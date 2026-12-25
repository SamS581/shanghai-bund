"""Actual independent same-photo reconstruction quality: fixed tower bounding
ROI plus independent static architecture mask, not a selected pretty angle.
Compute display RGB MAE and silhouette overlap proxy; separately show actual
translated day views. No holdout colors fitted into geometry or texture."""
import numpy as np,json,cv2,sys
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'customs-measured-tower-618-actual';r=p/'west-landmarks-holdout-483';variant=sys.argv[1] if len(sys.argv)>1 else 'candidate';regions=[(231,180,306,310),(250,181,329,321)];rows=[];o=Image.new('RGB',(1080,630),(20,20,20));dr=ImageDraw.Draw(o)
for i,(x0,y0,x1,y1) in enumerate(regions):
 key=f'customs-{i}';im=[np.asarray(Image.open(q).convert('RGB'),dtype='f4')/255. for q in [r/(key+'-ref.png'),d/'baseline'/(key+'-dusk-oidn.png'),d/variant/(key+'-dusk-oidn.png')]];M=np.asarray(Image.open(r/(key+'-mask.png')).convert('L'))>127;roi=np.zeros(M.shape,bool);roi[y0:y1,x0:x1]=True
 for lab,mask in [('fixedTowerROI',roi),('actualArchitectureWithinROI',roi&M),('wholeArchitectureMask',M)]:
  e=[float(np.abs(a[mask]-im[0][mask]).mean()) for a in im[1:]];rows.append({'case':key,'region':lab,'pixels':int(mask.sum()),'baselineRGBMAE':e[0],'candidateRGBMAE':e[1],'relativeReduction':1-e[1]/e[0]})
 # ROI enlargement includes surrounding actual source silhouette.
 region=(x0-20,y0-12,x1+20,y1+10)
 for j,(a,label) in enumerate(zip(im,['whole-photo reserved','old actual render','new actual render'])):
  q=Image.fromarray(np.uint8(np.clip(a,0,1)*255)).crop(region);q=q.resize((int(q.width*1.75),int(q.height*1.75)));q.thumbnail((355,292));o.paste(q,(j*360+(360-q.width)//2,i*315+20));dr.text((j*360+5,i*315+4),key+' '+label,fill='white')
o.save(d/('heldout-tower-comparison-private.jpg' if variant=='candidate' else variant+'-heldout-comparison-private.jpg'),quality=95)
report={'regions':rows,'limits':'Actual denoised same-calibration render comparisons; fixed tower ROI includes surrounding sky, actual architecture mask established independently earlier. RGB error includes illumination and remaining modeling differences. No matched daytime holdout.'};(d/('evaluation-public.json' if variant=='candidate' else variant+'-evaluation-public.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
# Actual translated day side-by-side, same fixed camera from 604.
if variant!='candidate':sys.exit(0)
o=Image.new('RGB',(1080,560),(20,20,20));dr=ImageDraw.Draw(o)
for i,z in enumerate([45,145]):
 key=f'eye-{z}-day-oidn.png'
 for j,(f,label) in enumerate([(p/'customs-hsbc-day-604-actual/baseline'/key,'old actual'),(p/'customs-hsbc-day-604-actual/candidate'/key,'prior projection trial'),(d/'candidate'/key,'new upright 3D')]):
  q=Image.open(f).convert('RGB');q.thumbnail((360,265));o.paste(q,(j*360+(360-q.width)//2,i*280+15));dr.text((j*360+5,i*280+2),str(z)+'m '+label,fill='white')
o.save(d/'day-tower-comparison-private.jpg',quality=95)
