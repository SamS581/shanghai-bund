"""Additional independent actual visible rail trace evaluation across
southern candidate blocks. Northern holdouts are heavily crowded;
the low-confidence northern scan is not selected."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
from learn_native_rail_evidence_339 import ground,route
from scipy.spatial.transform import Rotation
root=Path('near-rail-held-344');V=json.load(open(root/'views.json'));out=Path('extended-rail-qa-344');out.mkdir(exist_ok=True)
obs={
3:[[(68,436),(160,431),(250,426),(322,422)],[(390,420),(490,413)],[(645,405),(740,401),(790,371),(844,349),(920,338)],[(1000,334),(1048,334)],[(1180,355),(1239,369)]],
4:[[(220,398),(304,394),(450,385),(509,380)],[(563,375),(658,368)],[(790,365),(856,360)],[(1080,306),(1145,303),(1249,314)]],
5:[[(10,383),(68,367)],[(191,345),(238,337),(286,332)],[(410,336),(461,347),(493,359)],[(539,356),(604,349)],[(991,323),(1043,314)],[(1095,309),(1135,307)]],
6:[[(0,663),(111,637)],[(399,585),(500,562),(635,534),(693,520)],[(762,514),(838,502)],[(976,476),(1138,443)]],
7:[[(35,447),(145,428),(310,398),(498,361),(552,350)],[(610,342),(670,332)],[(775,317),(839,300)],[(937,254),(1060,250)],[(1125,245),(1147,241)]]
}
blocks={3:'15-120',4:'15-120',5:'115-180',6:'115-180',7:'274-294'}
def project(P,i):
 q=V[i];r=(P-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T;f,g,u,v=q['intrinsics'];xy=np.column_stack([r[:,0]/r[:,2]*f+u,r[:,1]/r[:,2]*g+v]);return xy[(r[:,2]>0)&(xy[:,0]>=0)&(xy[:,0]<1250)&(xy[:,1]>=0)&(xy[:,1]<760)]
rows=[];grid=Image.new('RGB',(1000,5*320),'#222')
for j,(i,segs) in enumerate(obs.items()):
 m=json.load(open(f'native-rail-scan-340-{blocks[i]}/curve.json'));p=m['points'];z0=np.array([q['z'] for q in p]);z=np.linspace(z0[0],z0[-1],max(2000,round((z0[-1]-z0[0])*100)));x=np.interp(z,z0,[q['x'] for q in p]);xx=np.interp(z,z0,[q['priorX'] for q in p]);A=project(np.column_stack([xx,ground(xx,z)+1.035,z]),i);B=project(np.column_stack([x,ground(x,z)+m['heightM'],z]),i)
 pts=[]
 for seg in segs:
  for u,v in zip(seg,seg[1:]):pts.extend(np.linspace(u,v,max(2,int(np.linalg.norm(np.array(v)-u)/2))))
 pts=np.array(pts);lo=max(A[:,0].min(),B[:,0].min());hi=min(A[:,0].max(),B[:,0].max());pts=pts[(pts[:,0]>=lo+3)&(pts[:,0]<=hi-3)];ea=cKDTree(A).query(pts)[0];eb=cKDTree(B).query(pts)[0]
 rows.append({'holdoutZ':V[i]['zM'],'block':blocks[i],'fixedTraceSamples':len(pts),'priorMedianPixels':float(np.median(ea)),'candidateMedianPixels':float(np.median(eb)),'priorMeanPixels':float(ea.mean()),'candidateMeanPixels':float(eb.mean())})
 im=Image.open(root/f'rail-{i}.jpg');d=ImageDraw.Draw(im)
 for ar,col in [(A,'#ff4444'),(B,'#00ffee')]:
  for k in range(len(ar)-1):
   if np.linalg.norm(ar[k+1]-ar[k])<15:d.line((tuple(ar[k]),tuple(ar[k+1])),fill=col,width=3)
 for ss in segs:d.line(ss,fill='#ffff00',width=1)
 im.thumbnail((500,304));grid.paste(im,(0,j*320));dd=ImageDraw.Draw(grid);dd.text((510,j*320+10),f'Withheld z {V[i]["zM"]:.1f} m',fill='white');dd.text((510,j*320+32),f'Median {np.median(ea):.1f} → {np.median(eb):.1f} px',fill='white');dd.text((510,j*320+54),'Red prior, cyan candidate, yellow actual',fill='white')
grid.save(out/'independent-extended-rail.jpg',quality=94)
rep={'views':rows,'meanMedianPriorPixels':float(np.mean([q['priorMedianPixels'] for q in rows])),'meanMedianCandidatePixels':float(np.mean([q['candidateMedianPixels'] for q in rows])),'northernRejected':'Few strong training supports due severe crowd occlusion; no selected full-route reconstruction.','limits':'Geometry-only manual static trace evaluation on additional independent whole photos. Mixed evidence segments must not be selected wholesale.'};(out/'report.json').write_text(json.dumps(rep,indent=2));print(rep)
