"""Additional fixed, source-only whole-photo validation masks for canopy.
Separate dark/colored vegetation interiors from bright neutral backdrop
inside coarse segmentation masks. Not fit or texture synthesis. Same
predeclared masks for every actual candidate. Retain full vegetation/
sky evaluation (1415/1434/1453), since excluding backdrop cannot establish
real canopy silhouettes or actual leaf appearance.
"""
import json,numpy as np,cv2,sys
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/route-native-canopy-1410');r=p/'holdout-1415';o=p/'foreground-evaluation-1456';o.mkdir(exist_ok=True);Q=json.load(open(r/'cases-private.json'));cv2.setNumThreads(1);masks={}
def luma(a):return a@np.array([.2126,.7152,.0722],'f4')
def fixed(q):
 k=q['case'];A=np.asarray(Image.open(r/(k+'-ref-private.png')).convert('RGB'),'f4')/255;v=np.asarray(Image.open(r/(k+'-veg-mask.png')).convert('L'))>0
 Y=luma(A);ch=A.max(-1)-A.min(-1);interior=cv2.erode(v.astype('u1'),np.ones((5,5),'u1'))>0;bright=(Y>.25)&(ch<.09);fore=interior&(Y<.43)&~bright
 # Exclude neighborhoods of obvious bright gaps so high-pass texture
 # metric is not dominated by reference building/sky outlines.
 fore=cv2.erode(fore.astype('u1'),np.ones((5,5),'u1'))>0
 backdrop=interior&bright;edge=v&~interior
 return A,{'foreground':fore,'brightBackdrop':backdrop,'vegetationEdge':edge,'allVegetation':v}
def detail(A,M):
 Y=luma(A);L=np.log(np.maximum(np.where(Y<.04045,Y/12.92,((Y+.055)/1.055)**2.4),.004));R=L-cv2.GaussianBlur(L,(0,0),1.5);n=cv2.erode(M.astype('u1'),np.ones((7,7),'u1'))>0
 return float(np.std(R[n]))if n.sum()>200 else None
for q in Q:
 A,M=fixed(q);k=q['case'];masks[k]=(A,M)
 for name,m in M.items():Image.fromarray(np.uint8(m)*255).save(o/(k+'-'+name+'-mask.png'))
rows=[]
for cand in (sys.argv[1:] or ['1415','1434','1453']):
 d=p/('actual-'+cand)
 for k,(R,M) in masks.items():
  fs=[d/(k+'-'+v+'-oidn.png')for v in ('off','infill')]
  if not all(f.exists() for f in fs):continue
  A,B=[np.asarray(Image.open(f).convert('RGB'),'f4')/255 for f in fs];assert A.shape==B.shape==R.shape;r0={'candidate':cand,'case':k,'actual':True}
  for name,mask in M.items():
   if mask.sum()<200:continue
   a,b=[float(abs(z[mask]-R[mask]).mean())for z in (A,B)];r0[name]={'fixedPixels':int(mask.sum()),'priorMAE':a,'infillMAE':b,'relativeReductionPct':100*(1-b/max(a,1e-8)),'sourceMedianRGB':np.median(R[mask],axis=0).tolist(),'priorMedianRGB':np.median(A[mask],axis=0).tolist(),'infillMedianRGB':np.median(B[mask],axis=0).tolist(),'sourceDetailRMS':detail(R,mask),'priorDetailRMS':detail(A,mask),'infillDetailRMS':detail(B,mask)}
  rows.append(r0)
rep={'fixedMasks':[{ 'case':k,**{name:int(m.sum())for name,m in M.items()}}for k,(R,M)in masks.items()],'rows':rows,'limits':'Fixed source-only whole-photo appearance evaluation, foreground dark/colored interior excludes obvious bright neutral backdrop; not exact leaf segmentation or true depth. All vegetation and sky metrics still required. Actual render pairs only, no fitting to reserve.'};(o/'foreground-evaluation-1456-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
