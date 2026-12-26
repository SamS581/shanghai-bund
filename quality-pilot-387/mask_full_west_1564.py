"""Private local research-only SegFormer Cityscapes dynamic masks.
No model weights in deliverable. Not a guaranteed semantic classifier.
Uses original old train masks and new TRAIN-only views; no reserve colors."""
import cv2,numpy as np,json,hashlib,time
from pathlib import Path
import onnxruntime as ort
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-full-masks-1564';D.mkdir(exist_ok=True);S=P/'west-full-feature-refine-1559'
prior=json.load(open(P/'west-join-feature-refine-1513/camera-list-1513-private.json'));oldidx={q['id']:i for i,q in enumerate(prior)}
if (S/'camera-list-1559-private.json').exists():cam=json.load(open(S/'camera-list-1559-private.json'))
else:
 N=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));fixed={q['id']for q in prior if not q['old']};old=sorted([q for q in N if q['id']in fixed],key=lambda q:q['candidateCameraLocalM'][2])[-8:];new=sorted([q for q in N if q['role']=='train-candidate'and q['sequence']!='r2KyS04ZVvRltxAJsOonIe'and q['id']not in fixed],key=lambda q:q['candidateCameraLocalM'][2]);cam=[{'id':q['id'],'old':i<len(old)}for i,q in enumerate(old+new)]
(D/'camera-order-1564-private.json').write_text(json.dumps([q['id']for q in cam]));files={f.stem:f for folder in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in folder.glob('*.jpg')}
W,H=1024,512
# Four overlapping rectilinear headings with pitched views avoid much of
# the distortion of equirectangular people. Model predictions stitched
# using central camera-ray weights, confidence-weighted class voting.
theta=(np.arange(W,dtype='f4')+.5)/W*2*np.pi;el=(.5-(np.arange(H,dtype='f4')+.5)/H)*np.pi;th,ee=np.meshgrid(theta,el)
RAY=np.stack([np.sin(th)*np.cos(ee),np.sin(ee),-np.cos(th)*np.cos(ee)],-1).astype('f4')
N=448;f=N/2/np.tan(np.deg2rad(52.));X,Y=np.meshgrid((np.arange(N,dtype='f4')+.5-N/2)/f,(N/2-np.arange(N,dtype='f4')-.5)/f)
SO=ort.SessionOptions();SO.intra_op_num_threads=2;SO.inter_op_num_threads=1;m=ort.InferenceSession('/tmp/join-model/model_quantized.onnx',sess_options=SO,providers=['CPUExecutionProvider']);inp=m.get_inputs()[0].name
cv2.setNumThreads(1);mu=np.array([.485,.456,.406],dtype='f4');std=np.array([.229,.224,.225],dtype='f4')
# Project to/from equirectangular camera-space. Near nadir not modeled.
views=[]
for pitch in [0.,-.62]:
 for a in np.arange(4)*np.pi/2:
  fw=np.array([np.sin(a)*np.cos(pitch),np.sin(pitch),-np.cos(a)*np.cos(pitch)],'f4');right=np.array([np.cos(a),0,np.sin(a)],'f4');up=np.cross(right,fw);vr=fw+X[...,None]*right+Y[...,None]*up;vr/=np.linalg.norm(vr,axis=-1,keepdims=True)
  sx=(np.mod(np.arctan2(vr[...,0],-vr[...,2]),2*np.pi)*W/(2*np.pi)-.5).astype('f4');sy=((.5-np.arcsin(vr[...,1])/np.pi)*H-.5).astype('f4')
  z=RAY@fw;u=(RAY@right)/np.maximum(z,.001);v=(RAY@up)/np.maximum(z,.001);px=(N/2+u*f-.5).astype('f4');py=(N/2-v*f-.5).astype('f4');valid=(z>0)&(px>1)&(px<N-2)&(py>1)&(py<N-2);w=np.where(valid,z**4,0).astype('f4');views.append((sx,sy,px,py,w))
rows=[]
for i,q in enumerate(cam):
 id=q['id']
 if q['old']:
  idx0=oldidx[id];lab=cv2.imread(str(P/'west-join-masks-1519'/f'camera-{idx0:02d}-labels.png'),0);assert lab is not None;lab=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST);conf=np.ones_like(lab,'f4')
 else:
  im=cv2.imread(str(files[id]),cv2.IMREAD_REDUCED_COLOR_4);im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);scores=np.zeros((19,H,W),'f4');weight=np.zeros((H,W),'f4')
  for sx,sy,px,py,w in views:
   patch=cv2.remap(im,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);a=(patch[:,:,::-1].astype('f4')/255.-mu)/std;log=m.run(None,{inp:a.transpose(2,0,1)[None]})[0][0];log-=np.max(log,axis=0);prob=np.exp(log);prob/=prob.sum(axis=0)
   for k in range(19):
    b=cv2.resize(prob[k],(N,N),interpolation=cv2.INTER_LINEAR);scores[k]+=cv2.remap(b,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*w
   weight+=w
  lab=scores.argmax(0).astype('u1');conf=scores.max(0)/np.maximum(weight,1e-6);lab[(weight<.01)|(conf<.45)]=255
 dyn=(lab>=11)&(lab<=18);bad=(lab==10)|(lab==255)|dyn;bad=cv2.dilate(bad.astype('u1'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))).astype(bool)
 cv2.imwrite(str(D/f'camera-{i:02d}-labels.png'),lab);cv2.imwrite(str(D/f'camera-{i:02d}-static.png'),(~bad).astype('u1')*255)
 rows.append({'cameraIndex':i,'oldTrain':q['old'],'dynamicCandidatePct':float(dyn.mean()*100),'retainedPct':float((~bad).mean()*100),'lowConfidencePct':float((lab==255).mean()*100)});print(rows[-1],flush=True)
rep={'trainViews':len(cam),'newInferredViews':sum(not q['old']for q in cam),'modelSource':'https://huggingface.co/Xenova/segformer-b0-finetuned-cityscapes-1024-1024','upstreamLicense':'https://github.com/NVlabs/SegFormer/blob/master/LICENSE','modelSHA256':hashlib.sha256(Path('/tmp/join-model/model_quantized.onnx').read_bytes()).hexdigest(),'rows':rows,'limits':'Local research masks only; model weights not redistributed. Novel night-domain labels imperfect. Excludes dynamic candidates, sky and low confidence; still require geometric/whole photo checks.'}
(D/'mask-1564-public.json').write_text(json.dumps(rep,indent=2))
