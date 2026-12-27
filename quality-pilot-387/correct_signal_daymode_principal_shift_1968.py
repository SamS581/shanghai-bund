"""Correct day source crop principal point, preserving calibrated physical
camera pose and focal length. Validate shift on manually withheld landmarks."""
import json,numpy as np
from pathlib import Path
O=Path('journey-expansion-1493/signal-east-multiview-1958');q=json.load(open(O/'east-day2-manual-recalibration-public.json'));P=np.array([r['triangulatedWorld']for r in q['controls']])
old=next(r for r in json.load(open(O/'east-mode-source-calibration-private.json'))['day']if r['group'].endswith('day-2-color'))
uv=np.array([[214,121],[213,305],[876,138],[812,282],[782,319],[747,304],[603,344],[694,378],[743,378]])*2
x=P[:,[0,2,1]].copy();x[:,1]*=-1;v=(x-np.array(old['originBlender']))@np.array(old['axesBlender']).T;w,h=old['imageDimensions'];fx,fy=np.array(old['focalNormalized'])*[w,h];p=v[:,:2]/v[:,2,None]*[fx,fy]+[w/2,h/2];test=np.array([r['heldOutControl']for r in q['controls']]);tr=~test;shift=np.median(uv[tr]-p[tr],axis=0);e0=np.linalg.norm(p-uv,axis=1);e1=np.linalg.norm(p+shift-uv,axis=1)
C=np.array(old['originBlender'])[[0,2,1]];C[2]*=-1;A=np.array(old['axesBlender'])[:,[0,2,1]];A[:,2]*=-1
K=[[fx,0,w/2+shift[0]],[0,fy,h/2+shift[1]],[0,0,1.]]
rep={'source':'day-2-color','principalShiftNativePixels':shift.tolist(),'fitLandmarks':int(tr.sum()),'heldOutLandmarks':int(test.sum()),'oldHeldOutMedianNativePx':float(np.median(e0[test])),'correctedHeldOutMedianNativePx':float(np.median(e1[test])),'correctedTrainingMedianNativePx':float(np.median(e1[tr])),'limits':'Corrects crop center only, physical camera pose and focal length unchanged; validated on reserved control landmarks. Actual source appearance and final novel mode renders not yet independently verified.'}
(O/'east-day2-principal-shift-public.json').write_text(json.dumps(rep,indent=2));(O/'east-day2-shift-camera-private.json').write_text(json.dumps({'sourceColor':old['sourceColor'],'originMap':C.tolist(),'frameMap':A.tolist(),'K':K,'imageDimensions':old['imageDimensions']},indent=2));print(rep)
