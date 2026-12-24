"""Private owner-authorized true daylight textures on local measured stereo
architecture with bounded same-region depth interpolation. Exclude people,
vehicles, moving flags and all unobserved source regions. Color holdouts
4269-to-4271 and 4273-to-4274 are predeclared in independent overlap checks;
final candidate additionally uses both views when geometry is plausible.
"""
import json,struct,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt,median_filter
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
reg=json.load(open('owner-west-private/registration.json'));owner=Path('owner-restored/sam-bund-prepared');out=Path('owner-west-day-private');out.mkdir(exist_ok=True)
origin=np.array(json.load(open('west-surfaces-v2/west-photo-manifest.json'))['origin']);A=np.load('historic-static-cloud.npy');P=A[(A[:,5]==2)&(A[:,7]>=1)&(A[:,4]>2)]
# Polygons drawn in fitted distorted 1400x1050 camera pixels,
# deliberately restricted to stationary visible walls/crowns and roofs.
polys={
'IMG_4269':[
[(0,402),(155,517),(345,540),(389,588),(385,715),(274,752),(0,745)],
[(402,519),(435,494),(464,489),(478,514),(551,520),(562,490),(602,488),(624,527),(635,713),(604,749),(401,752)],
[(772,560),(889,410),(963,398),(967,275),(1005,175),(1004,130),(1028,129),(1032,173),(1111,279),(1142,300),(1168,365),(1226,411),(1240,626),(1170,657),(1078,675),(920,696),(773,727)]],
'IMG_4271':[
[(0,478),(27,440),(66,442),(75,475),(120,474),(136,439),(166,438),(176,482),(269,533),(238,627),(82,696),(0,716)],
[(148,578),(258,548),(296,541),(382,544),(439,578),(445,642),(433,713),(148,714)],
[(451,528),(474,506),(489,502),(501,522),(547,520),(554,503),(579,503),(595,527),(603,688),(590,714),(446,716)],
[(699,562),(794,466),(802,409),(826,369),(821,265),(841,263),(845,298),(905,364),(929,396),(941,433),(975,449),(985,567),(937,591),(906,602),(840,639),(710,682)]],
'IMG_4273':[
[(263,672),(276,623),(337,616),(495,579),(537,570),(563,577),(598,569),(607,500),(622,456),(654,444),(666,417),(674,396),(691,380),(698,357),(711,358),(718,382),(739,389),(761,419),(785,454),(805,493),(814,530),(1030,488),(1041,483),(1042,603),(905,624),(840,630),(760,643),(670,645),(582,658),(470,678),(265,733)]],
'IMG_4274':[
[(0,548),(106,548),(132,515),(145,465),(177,429),(219,407),(256,374),(280,366),(288,342),(310,342),(320,368),(337,385),(355,417),(378,447),(402,495),(407,534),(615,534),(625,588),(578,618),(425,630),(311,625),(215,627),(0,625)],
[(817,448),(824,389),(846,370),(936,373),(943,389),(961,303),(968,260),(987,210),(996,172),(992,139),(1033,134),(1040,169),(1058,205),(1084,236),(1096,275),(1098,316),(1117,337),(1158,335),(1174,367),(1207,366),(1244,356),(1322,355),(1340,382),(1358,425),(1399,421),(1399,455),(1230,465),(1048,466),(976,463),(885,463)]]
}
rows=[]
for q in reg['views']:
 name=q['name']
 if name not in polys:continue
 if q['heldoutMatchesWithin12px']<5 or q['heldoutMedianValidPx']>4 or q['gpsXZDisagreementM']>12:continue
 W,H=q['size'];K=np.asarray(q['K'],np.float32);R=np.asarray(q['worldToCamera'],np.float32);C=np.asarray(q['cameraWorldM'],np.float32);image=cv2.imread(str(owner/'images'/q['imageFile']));image=cv2.resize(image,(W,H),interpolation=cv2.INTER_AREA);mask=np.zeros((H,W),np.uint8)
 for i,pp in enumerate(polys[name],1):cv2.fillPoly(mask,[np.array(pp,np.int32)],i)
 mx,my=cv2.initUndistortRectifyMap(K,np.array([q['radial'],0,0,0],np.float32),None,K,(W,H),cv2.CV_32FC1);image=cv2.remap(image,mx,my,cv2.INTER_LINEAR);mask=cv2.remap(mask,mx,my,cv2.INTER_NEAREST)
 N=700;M=525;fx=K[0,0]*N/W;fy=K[1,1]*M/H;cx=K[0,2]*N/W;cy=K[1,2]*M/H;L=cv2.resize(mask,(N,M),interpolation=cv2.INTER_NEAREST)
 X=P[:,:3];near=(np.linalg.norm(X[:,[0,2]]-C[[0,2]],axis=1)<155)&(np.abs(X[:,2]-C[2])<145);pc=(X[near]-C)@R.T;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*fx+cx-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*fy+cy-.5).astype(int)
 ok=(z>18)&(z<150)&(u>=0)&(u<N)&(v>=0)&(v<M);u=u[ok];v=v[ok];z=z[ok];valid=L[v,u]>0;u=u[valid];v=v[valid];z=z[valid]
 idx=v*N+u;order=np.argsort(idx);idx=idx[order];z=z[order];uniq,starts,counts=np.unique(idx,return_index=True,return_counts=True)
 D=np.zeros((M,N),np.float32)
 # Robust per-pixel depth median, rather than selecting rogue nearest point.
 for j,st,n in zip(uniq,starts,counts):D.ravel()[j]=np.median(z[st:st+n])
 measured=D>0;filled=np.zeros_like(D);distall=np.full_like(D,np.inf)
 for k in np.unique(L[L>0]):
  sel=measured&(L==k)
  if sel.sum()<20:continue
  dt,ix=distance_transform_edt(~sel,return_indices=True);allowed=(L==k)&(dt<43);fd=D[tuple(ix)];filled[allowed]=fd[allowed];distall[allowed]=dt[allowed]
 # Remove isolated depth dislocations, then fill gaps only within mask. Smooth
 # inferred regions while keeping actual measurements as anchors.
 med=median_filter(filled,size=5);good=(filled>0)&(med>0)&(~measured)&(abs(med-filled)<np.maximum(3,.08*filled));filled[good]=med[good];bad=measured&(med>0)&(abs(filled-med)>np.maximum(8,.17*filled));filled[bad]=0
 xs=np.arange(0,N,2);ys=np.arange(0,M,2);yy,xx=np.meshgrid(ys,xs,indexing='ij');d0=filled[yy,xx];ray=np.stack([(xx+.5-cx)/fx,(yy+.5-cy)/fy,np.ones_like(xx)],-1);world=(ray*d0[...,None])@R+C-origin
 uv=np.stack([(xx+.5)/N,1-(yy+.5)/M],-1)
 ids=np.arange(d0.size).reshape(d0.shape);faces=[];cls=L[yy,xx].ravel()
 for tri in [np.stack([ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]],-1),np.stack([ids[:-1,1:],ids[1:,:-1],ids[1:,1:]],-1)]:
  t=tri.reshape(-1,3);zz=d0.ravel()[t];labels=cls[t];ok=(zz>0).all(1)&(labels[:,0]==labels[:,1])&(labels[:,0]==labels[:,2])&((zz.max(1)-zz.min(1))<np.maximum(2.2,.09*zz.mean(1)));faces.append(t[ok])
 faces=np.concatenate(faces);used=np.unique(faces);lut=np.full(d0.size,-1,np.int32);lut[used]=np.arange(len(used));indices=lut[faces].astype('<u4')
 alpha=(mask>0)&(cv2.resize(np.uint8(filled>0),(W,H),interpolation=cv2.INTER_NEAREST)>0);alpha=cv2.erode(np.uint8(alpha)*255,np.ones((3,3),np.uint8))
 with open(out/(name+'.bin'),'wb') as f:f.write(struct.pack('<II',len(used),indices.size));f.write(world.reshape(-1,3)[used].astype('<f4').tobytes());f.write(uv.reshape(-1,2)[used].astype('<f4').tobytes());f.write(indices.tobytes())
 rgba=np.dstack([cv2.cvtColor(image,cv2.COLOR_BGR2RGB),alpha]);Image.fromarray(rgba).save(out/(name+'.webp'),quality=94,method=3)
 # Store depth for offline projection consistency/held-out image color tests.
 np.savez_compressed(out/(name+'-depth.npz'),depth=filled,mask=alpha,K=K,R=R,C=C)
 rows.append({'id':name,'cameraWorldM':C.tolist(),'meshFile':name+'.bin','colorFile':name+'.webp','vertices':len(used),'triangles':len(faces),'measuredPixels':int(measured.sum()),'interpolatedPixels':int((filled>0).sum()-measured.sum()),'photoPixels':int((alpha>128).sum()),'role':'validation-color' if name in ['IMG_4271','IMG_4274'] else 'source'})
 print(rows[-1],flush=True)
json.dump({'source':'Owner-authorized photographs, private derivative with Mapillary training-only reconstructed geometry','origin':origin.tolist(),'default':False,'maxSourceDistanceM':25,'rows':rows,'limits':'Two local west-facing daylight regions, manually restricted architectural photo masks, depth from training stereo with bounded same-facade interpolation; heldout color overlap evaluation uses 4271,4274 separately before final candidate; no private raw original or GPS metadata published.'},open(out/'manifest.json','w'),indent=2)
