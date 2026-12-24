"""Fit a shared angular calibration correction against actual illuminated
training roof features. Leave-one-training-view-out check. Reuse the same
correction on two whole-photo color holdouts without refitting them.
Private marks/cameras saved locally; public report contains aggregate only.
"""
exec(open('audit_night_structure_355.py').read().split('views=json.load')[0])
from scipy.optimize import least_squares
views=json.load(open(root/'manifest.json'))['views']; labels=json.load(open(out/'roof-marks-private.json')); data=[]
for i,v in enumerate(views):
 R=Rotation.from_quat(np.asarray(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();C=np.asarray(v['cameraWorldM']);K=np.asarray(v['K']); pc=(P-C)@R.T;pr=pc[:,:2]/pc[:,2,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
 top0=np.flatnonzero((G==0)&(P[:,1]>P[G==0,1].max()-6)); top1=np.flatnonzero((G==1)&(P[:,1]>P[G==1,1].max()-6));
 right=top1[np.argmax(pr[top1,0])];data.append((pc[top0],pc[right],K,np.asarray(labels[i])))
def errors(rot,subset):
 E=Rotation.from_rotvec(rot).as_matrix();rows=[]
 for j in subset:
  A,B,K,Y=data[j];a=A@E.T;b=E@B;u=np.median(a[:,0]/a[:,2]*K[0,0]+K[0,2]);b=b[:2]/b[2]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]];rows.extend([u-Y[0],b[0]-Y[1],b[1]-Y[2]])
 return np.array(rows)
def fit(subset):return least_squares(lambda r:np.r_[errors(r,subset),r*10],np.zeros(3),bounds=(-.06,.06),loss='soft_l1',f_scale=3).x
rot=fit(range(7));before=[];after=[]
for i in range(7):
 r=fit([j for j in range(7) if j!=i]);before.extend(abs(errors([0,0,0],[i])));after.extend(abs(errors(r,[i])))
def corrected(v):
 V=dict(v);R=Rotation.from_quat(np.asarray(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();R=Rotation.from_rotvec(rot).as_matrix()@R;V['quatWXYZ']=Rotation.from_matrix(R).as_quat()[[3,0,1,2]].tolist();return V
report={'trainingViews':7,'trainingMarks':21,'medianLeaveOneTrainingViewOutAbsolutePixelErrorBefore':float(np.median(before)),'medianLeaveOneTrainingViewOutAbsolutePixelErrorAfter':float(np.median(after)),'maxAfter':float(np.max(after)),'limits':'Three roof-coordinate observations per training camera, two iconic towers. Angular correction only; no held-out photo colors or landmark fit. Geometry still approximate and other regions not validated.'};(out/'alignment-report.json').write_text(json.dumps(report,indent=2));(out/'camera-correction-private.json').write_text(json.dumps({'rotvec':rot.tolist(),'train':[corrected(v) for v in views]},indent=2));print(report,rot)
