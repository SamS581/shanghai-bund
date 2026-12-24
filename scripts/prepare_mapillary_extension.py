"""New contiguous north block with shared overlap and frozen original holdouts."""
import argparse,json,hashlib,shutil
from pathlib import Path
import numpy as np,cv2,onnxruntime as ort
from PIL import Image
from prepare_mapillary_pilot import camera_poses,segment,HOLDOUT
NEW_HOLDOUT={'2904491363256981','1354079706773316','1784066359317934'}
def main():
 p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('previous',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 cv2.setNumThreads(1);o=ort.SessionOptions();o.intra_op_num_threads=2;sess=ort.InferenceSession(str(a.model),o,providers=['CPUExecutionProvider'])
 a.out.mkdir(exist_ok=True,parents=True);poses=camera_poses(a.cache,-105,-47,HOLDOUT|NEW_HOLDOUT)
 old=json.load(open(a.previous/'poses.json'))['poses'];oldBy={q['id']:q for q in old};rows=[]
 for v in poses:
    id=v['id'];target=a.out/(id+'-rgb.webp');label=a.out/(id+'-labels.png')
    if id in oldBy:
        assert v['role']==oldBy[id]['role'] and np.max(abs(np.array(v['cameraLocalM'])-oldBy[id]['cameraLocalM']))<1e-8
        shutil.copyfile(a.previous/(id+'-rgb.webp'),target);shutil.copyfile(a.previous/(id+'-labels.png'),label);v['sharedPreviousPose']=True
        lab=np.array(Image.open(label))
    elif target.exists() and label.exists():lab=np.array(Image.open(label));v['sharedPreviousPose']=False
    else:
        im=np.array(Image.open(a.cache/(id+'.jpg')).convert('RGB'));lab=segment(im,sess)
        Image.fromarray(cv2.resize(im,(3840,1920),interpolation=cv2.INTER_AREA)).save(target,quality=91,method=4)
        Image.fromarray(lab).save(label);v['sharedPreviousPose']=False
    v['classCounts']={str(k):int((lab==k).sum()) for k in range(19)};rows.append(v)
    print(v['role'],id,'C',np.round(v['cameraLocalM'],3),'overlap',v['sharedPreviousPose'],flush=True)
    report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; same provider cluster and local ENU frame','modelSHA256':hashlib.sha256(a.model.read_bytes()).hexdigest(),'poses':rows,'limits':'New holdout IDs fixed before depth matching; prior holdouts remain held out. Segmentation is approximate; original photos are not committed.'}
    (a.out/'poses.json').write_text(json.dumps(report,indent=2)+'\n')
 assert len(rows)==20 and sum(q['role']=='holdout' for q in rows)==4
 print('Validated',len(rows),'poses,',sum(q['sharedPreviousPose'] for q in rows),'shared previous poses',flush=True)
if __name__=='__main__':main()
