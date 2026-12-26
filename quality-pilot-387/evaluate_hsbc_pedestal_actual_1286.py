"""Compare actual three modern night reference cameras with fixed
mapped pedestal polygon mask and previous physical landmark masks.
The translated walking view is unmatched. No heldout photo texture fit."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');src=p/'modern-west-night-1187';d=src/'actual';base=d/'fixedCapWest';new=d/'pedestalWest';Q=json.load(open(src/'registration-1187-private.json'))+[json.load(open(src/'registration-wide-1188-private.json'))]
P=np.array(json.load(open(p/'hsbc-pedestal-1283/scene-1285-public.json'))['frontPolygonWorldM']);rows=[];proof=[]
for i,k in enumerate(['west-00','west-01','west-02']):
 files=[d/(k+'-ref-undistorted.png'),base/(k+'-oidn.png'),new/(k+'-oidn.png')]
 if not all(x.exists() for x in files):continue
 ims=[Image.open(x).convert('RGB') for x in files];w,h=ims[1].size;A=[np.asarray(x,'f4')/255 for x in ims];q=Q[i];xyz=(P-np.asarray(q['cameraWorldM']))@np.asarray(q['R']).T;fx=q['K'][0][0]*w/q['size'][0];u=xyz[:,:2]/xyz[:,2,None]*fx+[w/2,h/2]
 m=np.zeros((h,w),'u1');cv2.fillConvexPoly(m,cv2.convexHull(np.rint(u).astype('i4')),1);m=cv2.dilate(m,np.ones((5,5),'u1'))>0;regions={'actualPedestalUnion':m,'wholeFrame':np.ones((h,w),bool)}
 for f in d.glob(k+'-*-mask.png'):
  name=f.name[len(k)+1:-9]
  if 'sky' not in name:regions[name]=np.array(Image.open(f))>0
 row={'case':k,'regions':{}}
 for name,M in regions.items():
  if not M.any():continue
  x,y=[float(abs(z[M]-A[0][M]).mean()) for z in A[1:]];row['regions'][name]={'pixels':int(M.sum()),'fixedCapMAE':x,'physicalRecessMAE':y,'relativeImprovementPct':100*(1-y/max(x,1e-8))}
 rows.append(row);im=Image.new('RGB',(1500,520),'#222');dr=ImageDraw.Draw(im)
 for j,x in enumerate(ims):
  x=x.copy();x.thumbnail((500,330));im.paste(x,(j*500,0));dr.text((j*500+4,332),k+' | '+['source','prior fixedCap actual','physical recess actual'][j],fill='white')
  # Native geometry polygon crop at increased scale, same area for all.
  bb=[max(0,int(u[:,0].min()-12)),max(0,int(u[:,1].min()-12)),min(w,int(u[:,0].max()+12)),min(h,int(u[:,1].max()+12))];z=ims[j].crop(bb);z.thumbnail((490,160));im.paste(z,(j*500,356))
 proof.append(im)
walk=p/'west-walk-night-1224-actual';a=walk/'west-center-fixedCapWalk-oidn.png';b=walk/'west-center-pedestalWalk-oidn.png'
if a.exists() and b.exists():
 im=Image.new('RGB',(1500,480),'#222');dr=ImageDraw.Draw(im)
 for j,f in enumerate([a,b]):
  v=Image.open(f).convert('RGB');v.thumbnail((750,455));im.paste(v,(750*j,0));dr.text((750*j+4,458),['prior actual walk','physical opening actual walk'][j],fill='white')
 proof.append(im)
if proof:
 im=Image.new('RGB',(1500,sum(v.height for v in proof)),'#222');y=0
 for v in proof:im.paste(v,(0,y));y+=v.height
 im.save(d/'comparison-pedestal-1286-private.jpg',quality=94)
(d/'evaluation-pedestal-1286-public.json').write_text(json.dumps({'rows':rows,'limits':'Same-camera actual night render, fixed-world polygon target. Real source texture only on outer wall. Recess and column dimensions inferred from source proportions; walking view unmatched.'},indent=2));print(rows)
