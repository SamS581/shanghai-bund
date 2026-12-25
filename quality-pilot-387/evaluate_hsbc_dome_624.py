"""Evaluate actual same-calibration HSBC heldouts in fixed predeclared
dome/lantern ROI including surrounding sky and actual independently defined
architectural mask. Also deliver actual eye-height day comparison."""
import sys,json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'hsbc-measured-dome-624-actual';ref=p/'west-landmarks-holdout-483';variant=sys.argv[1] if len(sys.argv)>1 else 'candidate';regions=[(245,140,372,254),(265,168,373,274)];out=Image.new('RGB',(900,460),(20,20,20));dr=ImageDraw.Draw(out);rows=[]
for i,(x,y,X,Y) in enumerate(regions):
 k=f'hsbc-{i}';files=[ref/(k+'-ref.png'),d/'baseline'/(k+'-dusk-oidn.png'),d/variant/(k+'-dusk-oidn.png')];a=[np.asarray(Image.open(f).convert('RGB'),dtype='f4')/255 for f in files];m=np.array(Image.open(ref/(k+'-mask.png')).convert('L'))>127;roi=np.zeros(m.shape,bool);roi[y:Y,x:X]=True
 for label,mask in [('fixedDomeROI',roi),('actualArchitectureInROI',roi&m),('wholeArchitectureMask',m)]:
  err=[float(np.abs(v[mask]-a[0][mask]).mean()) for v in a[1:]];rows.append({'case':k,'region':label,'pixels':int(mask.sum()),'baselineRGBMAE':err[0],'candidateRGBMAE':err[1],'relativeReduction':1-err[1]/err[0]})
 for j,(q,l) in enumerate(zip(files,['whole-photo reserved','old actual roof','new actual roof'])):
  im=Image.open(q).convert('RGB').crop((x,y,X,Y));im=im.resize((round(im.width*1.8),round(im.height*1.8)));im.thumbnail((290,200));out.paste(im,(j*300+(300-im.width)//2,i*230+22));dr.text((j*300+5,i*230+4),k+' '+l,fill='white')
out.save(d/(variant+'-heldout-comparison-private.jpg'),quality=95);(d/(variant+'-evaluation-public.json')).write_text(json.dumps({'rows':rows,'limits':'Actual matched render comparisons, fixed ROI and independent static mask. RGB MAE includes global color differences and remaining modeling gaps; no matching independent daytime photo.'},indent=2));print(json.dumps(rows,indent=2))
if (d/variant/'eye-145-day-oidn.png').exists():
 out=Image.new('RGB',(900,460),(20,20,20));dr=ImageDraw.Draw(out)
 for j,(q,l) in enumerate([(p/'customs-hsbc-day-604-actual/baseline/eye-145-day-oidn.png','old baseline'),(p/'customs-measured-tower-618-actual/candidate/eye-145-day-oidn.png','upright Customs'),(d/variant/'eye-145-day-oidn.png','new physical HSBC dome')]):
  im=Image.open(q).convert('RGB');im.thumbnail((300,300));out.paste(im,(j*300,20));dr.text((j*300+5,4),l,fill='white');im=Image.open(q).convert('RGB').crop((40,115,470,322));im.thumbnail((300,135));out.paste(im,(j*300,322))
 out.save(d/(variant+'-day-comparison-private.jpg'),quality=95)
