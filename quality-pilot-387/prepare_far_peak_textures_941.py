"""Fixed native source-only photo masks for two separately positioned
distant pyramid buildings. Exclude nearer architectural occluders.
No reserved geometry or whole-photo holdout image colors used."""
from pathlib import Path
from PIL import Image
import cv2,json,numpy as np
cv2.setNumThreads(1);d=Path('quality-pilot-387/west-far-towers-937');M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
polys={'gold':{249:[(514,375),(548,415),(557,442),(570,447),(570,515),(454,499),(454,453),(469,440)],253:[(513,375),(549,414),(559,443),(572,448),(572,511),(450,503),(450,450),(466,439)],256:[(511,374),(550,416),(557,442),(574,449),(574,508),(456,501),(456,450),(468,438)],268:[(511,376),(549,417),(558,444),(575,449),(575,519),(460,521),(460,456),(472,442)]},
'green':{253:[(666,331),(687,356),(688,407),(687,534),(606,514),(605,447),(619,389),(646,350)],259:[(669,332),(709,379),(710,444),(692,506),(609,514),(609,448),(622,388)],262:[(669,332),(709,381),(710,445),(692,506),(609,514),(610,447),(624,387)],268:[(669,334),(713,385),(717,435),(693,516),(610,515),(610,448),(624,387)]}}
rows={}
for name,ps in polys.items():
 out=[]
 for k,poly in ps.items():
  q=M[k];im=np.asarray(Image.open(d/f'view-{k}.jpg').convert('RGB'));mask=np.zeros(im.shape[:2],np.uint8);cv2.fillPoly(mask,[np.array(poly,np.int32)],255);mask=cv2.erode(mask,np.ones((5,5),np.uint8));mask=cv2.GaussianBlur(mask,(5,5),.8)
  f=f'{name}-{k}-native-941-rgba.png';Image.fromarray(np.dstack([im,mask])).save(d/f)
  out.append(dict(q,file=f,opaquePixels=int((mask>200).sum())))
 rows[name]=out
(d/'native-941-private.json').write_text(json.dumps(rows,indent=2));print({k:sum(q['opaquePixels'] for q in a) for k,a in rows.items()})
