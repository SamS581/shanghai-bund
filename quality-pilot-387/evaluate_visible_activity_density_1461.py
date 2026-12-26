"""Actual aggregate occupancy, same fixed expanded ROI, independent source.
Do not conflate silhouettes with population count or individual matching."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'visible-density-1461-actual';src=p/'wide-edge-crowd-1180';old=p/'route-crowd-990';Q=json.load(open(src/'wide-holdouts-1182-private.json'));rows=[];proof=Image.new('RGB',(1920,688),'#222');g=ImageDraw.Draw(proof)
for j,q in enumerate(Q):
 k=q['key'];M=np.asarray(Image.open(src/(k+'-wide-roi-private.png')))>0;em=np.asarray(Image.open(src/(k+'-edge-roi-private.png')))>0;im=Image.open(old/(k+'-native-993-private.png')).convert('RGB');proof.paste(im,(0,344*j+24));g.text((4,344*j+4),k+' independent source',fill='white');row={'view':k,'sourceWideCoverage':q['wideSourceCoverage'],'sourceEdgeCoverage':q['edgeSourceCoverage'],'roiPixels':int(M.sum())}
 for i,v in enumerate(['base','visible-density']):
  f=d/(k+'-'+v+'-oidn.png')
  if not f.exists():continue
  proof.paste(Image.open(f).convert('RGB'),(640*(i+1),344*j+24));g.text((640*(i+1)+5,344*j+4),v+' actual render',fill='white')
  dp=d/(k+'-'+v);exr=next(dp.glob('crowd-id-*.exr'),None);assert exr,dp;a=cv2.imread(str(exr),cv2.IMREAD_UNCHANGED);assert a is not None and a.shape[:2]==M.shape,(exr,a.shape if a is not None else None,M.shape)
  if a.ndim==3:a=a[:,:,0]
  person=np.abs(a-32760.)<.1;assert person.sum()>25,(k,v,a.min(),a.max())
  Image.fromarray(person.astype('u1')*255).save(d/(k+'-'+v+'-crowd-mask.png'));row[v+'WideCoverage']=float(person[M].mean());row[v+'EdgeCoverage']=float(person[em].mean());row[v+'WideAbsoluteCoverageError']=float(abs(person[M].mean()-q['wideSourceCoverage']));row[v+'EdgeAbsoluteCoverageError']=float(abs(person[em].mean()-q['edgeSourceCoverage']))
 rows.append(row)
proof.save(d/'comparison-1461-private.jpg',quality=94);rep={'rows':rows,'limits':'Whole-photo source aggregate person-class coverage versus actual authored crowd index pass, not exact people locations/count/dynamic motion. Edge and total projected source volume may overlap.'};(d/'evaluation-1461-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

proof=Image.new('RGB',(1536,1050),'#222');g=ImageDraw.Draw(proof)
for i,k in enumerate(('north-eye-dusk','central-west-eye-dusk')):
 for j,v in enumerate(('base','visible-density')):
  f=d/(k+'-'+v+'-oidn.png')
  if not f.exists():continue
  im=Image.open(f).convert('RGB');im.thumbnail((768,512));proof.paste(im,(j*768,i*525));g.text((j*768+4,i*525+512),k+' '+v+' actual eye height',fill='white')
proof.save(d/'walking-comparison-1461-private.jpg',quality=93)
