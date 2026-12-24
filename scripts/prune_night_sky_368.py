"""Conservative night Gaussian centre rejection using seven TRAIN silhouette
views and corrected poses. A center must lie well above detected architecture
in >=4 views and in no >=2 valid architecture interiors. Do not clip unseen
sides. Independent original holdouts used only for a spatial audit, not fit."""
import json,numpy as np,cv2
from scipy.spatial.transform import Rotation
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(1);root=Path('private-night-train');hr=Path('private-night-holdout');out=Path('night-sky-prune-368');out.mkdir(exist_ok=True);base=Path('night-combined-browser-366/candidate/Full-scene');m=json.load(open(base/'scene-manifest.json'));night=m['lightingVariants']['night']['farFile'];t=next(x for x in m['splat']['tiles'] if x['id']=='shared-far');prior=np.fromfile(base/t['pearlModeMasks']['night']['file'],'u1')>0;O=np.array(t['originM']);E=Rotation.from_rotvec(json.load(open('night-structure-355/camera-correction-private.json'))['rotvec']).as_matrix()
with open(base/night,'rb') as f:
 h=[]
 while True:
  row=f.readline().decode('ascii').strip();h.append(row)
  if row=='end_header':break
 n=int(next(q.split()[-1] for q in h if q.startswith('element vertex ')));cols=[q for q in h if q.startswith('property ')];A=np.fromfile(f,'<f4').reshape(n,len(cols))
assert n==len(prior);P=A[:,:3]+O;ids=np.flatnonzero(prior&(P[:,1]>25)&(P[:,1]<800)&(P[:,0]>250));Q=P[ids];sky=np.zeros(len(ids),'u1');arch=sky.copy();seen=sky.copy();rows=[]
def classify(q,root,role):
 R=E@Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();C=np.array(q['cameraWorldM']);K=np.array(q['K']);pc=(Q-C)@R.T;z=pc[:,2];u=pc[:,0]/np.maximum(z,1)*K[0,0]+K[0,2];v=pc[:,1]/np.maximum(z,1)*K[1,1]+K[1,2];lab=np.array(Image.open(root/role/'masks'/(q['name']+'.png')))>0;H,W=lab.shape;inside=(z>25)&(u>10)&(u<W-10)&(v>10)&(v<H-10);x=np.clip(np.rint(u).astype(int),0,W-1);y=np.clip(np.rint(v).astype(int),0,H-1);top=np.argmax(lab,axis=0);has=lab.any(0);# bound near-mask region with 8px margin in original photograph
 top=cv2.erode(top.astype('f4')[None],np.ones((1,11),'u1'))[0];sky=inside&has[x]&(v<top[x]-10);interior=cv2.erode(np.uint8(lab),np.ones((9,9),'u1'))>0;arch=inside&interior[y,x];return sky,arch,inside,u,v
for j,q in enumerate(json.load(open(root/'manifest.json'))['views']):
 assert q['role']=='train';s,a,v,_,_=classify(q,root,'train');sky+=s;arch+=a;seen+=v;rows.append({'ordinal':j,'skyCentres':int(s.sum()),'architectureCentres':int(a.sum()),'inFrameCentres':int(v.sum())})
remove=(sky>=4)&(arch<=1)&(sky/np.maximum(seen,1)>=.67);keep=prior.copy();keep[ids[remove]]=False;assert keep.sum()>prior.sum()*.8
(out/'night-sky-prune-368.bin').write_bytes(keep.astype('u1').tobytes());holds=[];grid=Image.new('RGB',(1200,2*390),'#111');d=ImageDraw.Draw(grid)
for j,q in enumerate(json.load(open(hr/'manifest.json'))['views']):
 assert q['role']=='holdout';s,a,v,u,y=classify(q,hr,'holdout');h={'ordinal':j,'removedInFrame':int((remove&v).sum()),'removedSafeSky':int((remove&s).sum()),'removedInteriorArchitecture':int((remove&a).sum()),'removedUnclassified':int((remove&v&~s&~a).sum())};holds.append(h)
 im=Image.open(hr/'holdout/images'/q['name']).convert('RGB');scale=min(590/im.width,330/im.height);im=im.resize((round(im.width*scale),round(im.height*scale)));dr=ImageDraw.Draw(im)
 for x,yy,good in zip(u[remove&v]*scale,y[remove&v]*scale,s[remove&v]):dr.point((x,yy),fill='#33ff66' if good else '#ff5050')
 x=j*600;grid.paste(im,(x,30));d.text((x+5,5),f'Holdout {j}: removed centres, green = conservative sky',fill='white');d.text((x+5,365),f'{h["removedSafeSky"]} safe sky; {h["removedInteriorArchitecture"]} inside architecture',fill='white')
grid.save(out/'holdout-private.jpg',quality=95);report={'inputPoints':n,'priorKept':int(prior.sum()),'eligible':len(ids),'additionalRemoved':int(remove.sum()),'kept':int(keep.sum()),'trainingViews':7,'minSkyVotes':4,'training':rows,'holdouts':holds,'limits':'Actual points projected into two independent owner photo masks; green indicates conservatively classified sky, not actual render. Center rejection only; broad silhouettes can miss objects, so actual browser QA is required.'};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
