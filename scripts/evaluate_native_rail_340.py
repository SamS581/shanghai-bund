"""Independent whole-photo geometry-only check: visible handrail upper line
was not used for fit. Compare baseline/candidate projected lines along
the frozen candidate interval. This does NOT benchmark overall render."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
route=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));model=json.load(open('native-rail-scan-340-175-278/curve.json'));root=Path('near-rail-held-340');V=json.load(open(root/'views.json'));out=Path('native-rail-scan-qa-340');out.mkdir(exist_ok=True)
# Near-rail visible parts only. People, piers and uncertain occluded sections excluded.
obs={
 0:[[(0,479),(54,472),(109,453)],[(204,412),(269,385),(335,368),(406,354),(470,346)],[(528,344),(590,345),(661,348),(736,364),(809,352)],[(930,338),(1049,319)],[(1118,310),(1249,287)]],
 1:[[(51,577),(123,561),(217,542),(315,486),(394,443),(451,425)],[(513,399),(574,389),(624,379),(723,372)],[(802,375),(871,385),(963,401),(1047,379)]],
 2:[[(214,550),(313,530),(420,509),(478,469),(516,444)],[(590,407),(678,375),(782,356),(939,360)],[(993,368),(1032,373),(1095,351)]],
 3:[[(0,528),(100,507),(228,483)],[(428,446),(550,420),(592,381),(653,348),(730,325),(805,313)],[(865,312),(945,315),(1014,324),(1069,312)]],
 4:[[(0,575),(210,529),(395,484)],[(570,444),(665,423)],[(742,369),(792,343),(875,318),(966,307),(1013,307)],[(1106,313),(1152,294)]]
}
a,b,c=route['ground']['planeBands'][-1]['planeYXZ'];P=np.array([[r['x'],a*r['x']+b*r['z']+c+model['heightM'],r['z']] for r in model['points']]);zs=np.linspace(P[0,2],P[-1,2],1500);xx=np.interp(zs,P[:,2],P[:,0]);cand=np.column_stack([xx,a*xx+b*zs+c+model['heightM'],zs]);anc=np.array(sorted([q['pose']['cameraLocalM'] for q in route['views']],key=lambda q:q[2]));nodes=route['railExtension']['nodes'];oo=np.interp(zs,anc[:,2],anc[:,0])+np.maximum(3.5,np.interp(zs,[r['zM'] for r in nodes],[r['offsetM'] for r in nodes]));prior=np.column_stack([oo,a*oo+b*zs+c+1.035,zs])
def project(P,i):
 q=V[i];qP=(P-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T;f,g,u,v=q['intrinsics'];UV=np.column_stack([qP[:,0]/qP[:,2]*f+u,qP[:,1]/qP[:,2]*g+v]);return UV[(qP[:,2]>0)&(UV[:,0]>=0)&(UV[:,0]<1250)&(UV[:,1]>=0)&(UV[:,1]<760)]
grid=Image.new('RGB',(1250,5*398),'#222');res=[]
for i,segs in obs.items():
 A=project(prior,i);B=project(cand,i);pts=[]
 for ss in segs:
  for u,v in zip(ss,ss[1:]):
   n=max(2,int(np.linalg.norm(np.array(v)-u)/2));pts.extend(np.linspace(u,v,n))
 pts=np.array(pts);lo=max(A[:,0].min(),B[:,0].min());hi=min(A[:,0].max(),B[:,0].max());pts=pts[(pts[:,0]>=lo+5)&(pts[:,0]<=hi-5)]
 da=cKDTree(A).query(pts)[0];db=cKDTree(B).query(pts)[0];res.append({'holdout':i,'zM':V[i]['zM'],'fixedTraceSamples':len(pts),'priorMedianPixels':float(np.median(da)),'candidateMedianPixels':float(np.median(db)),'priorMeanPixels':float(da.mean()),'candidateMeanPixels':float(db.mean()),'commonU':[float(lo),float(hi)]})
 im=Image.open(root/f'rail-{i}.jpg');d=ImageDraw.Draw(im)
 for xx in [A,B]:
  for j in range(len(xx)-1):
   if np.linalg.norm(xx[j+1]-xx[j])<15:d.line((tuple(xx[j]),tuple(xx[j+1])),fill='#ff5252' if xx is A else '#00ffff',width=3)
 for ss in segs:d.line(ss,fill='#ffff00',width=1)
 im.thumbnail((625,380));grid.paste(im,(0,i*398));d=ImageDraw.Draw(grid);d.text((635,i*398+10),f'Withheld z={V[i]["zM"]:.2f} m',fill='white');d.text((635,i*398+35),'Red: prior / cyan: automated / yellow: actual trace',fill='white');d.text((635,i*398+55),f'Median error {np.median(da):.1f} -> {np.median(db):.1f} px',fill='white');d.text((635,i*398+75),f'{len(pts)} fixed trace samples',fill='white')
grid.save(out/'holdout-rail-curve.jpg',quality=95)
report={'views':res,'meanMedianPriorPixels':float(np.mean([x['priorMedianPixels'] for x in res])),'meanMedianCandidatePixels':float(np.mean([x['candidateMedianPixels'] for x in res])),'limits':'Manually marked visible static top rail on five independently withheld original photos, prior/candidate projected at identical calibrated cameras. Pixel distance to nearest point on sampled line within common image-x range. Geometry-only; not integrated rendering or laser survey.'};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
