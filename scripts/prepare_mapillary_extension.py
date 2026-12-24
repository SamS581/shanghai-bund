"""Contiguous extension block with shared overlap and frozen original holdouts."""
import argparse,json,hashlib,shutil
from pathlib import Path
import numpy as np,cv2,onnxruntime as ort
from PIL import Image
from prepare_mapillary_pilot import camera_poses,segment,HOLDOUT
NEW_HOLDOUT={'2904491363256981','1354079706773316','1784066359317934'}
def main():
 p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('previous',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);p.add_argument('--min-z',type=float,default=-105);p.add_argument('--max-z',type=float,default=-47);p.add_argument('--holdout',action='append');p.add_argument('--exclude',action='append',default=[]);p.add_argument('--expected-photos',type=int,default=20);p.add_argument('--expected-holdouts',type=int,default=4);p.add_argument('--poses-only',action='store_true');a=p.parse_args()
 cv2.setNumThreads(1);o=ort.SessionOptions();o.intra_op_num_threads=2;sess=ort.InferenceSession(str(a.model),o,providers=['CPUExecutionProvider'])
 a.out.mkdir(exist_ok=True,parents=True);poses=camera_poses(a.cache,a.min_z,a.max_z,HOLDOUT|NEW_HOLDOUT|set(a.holdout or []))
 excluded=[v for v in poses if v['id'] in set(a.exclude)];assert len(excluded)==len(set(a.exclude));poses=[v for v in poses if v['id'] not in set(a.exclude)]
 old=json.load(open(a.previous/'poses.json'))['poses'];oldBy={q['id']:q for q in old};rows=[]
 for v in poses:
    id=v['id'];target=a.out/(id+'-rgb.webp');label=a.out/(id+'-labels.png')
    if id in oldBy:
        assert v['role']==oldBy[id]['role'] and np.max(abs(np.array(v['cameraLocalM'])-oldBy[id]['cameraLocalM']))<1e-8
        v['sharedPreviousPose']=True
        if not a.poses_only:
            shutil.copyfile(a.previous/(id+'-rgb.webp'),target);shutil.copyfile(a.previous/(id+'-labels.png'),label);lab=np.array(Image.open(label))
    elif a.poses_only:v['sharedPreviousPose']=False
    elif target.exists() and label.exists():lab=np.array(Image.open(label));v['sharedPreviousPose']=False
    else:
        im=np.array(Image.open(a.cache/(id+'.jpg')).convert('RGB'));lab=segment(im,sess)
        Image.fromarray(cv2.resize(im,(3840,1920),interpolation=cv2.INTER_AREA)).save(target,quality=91,method=4)
        Image.fromarray(lab).save(label);v['sharedPreviousPose']=False
    if not a.poses_only:v['classCounts']={str(k):int((lab==k).sum()) for k in range(19)}
    rows.append(v)
    print(v['role'],id,'C',np.round(v['cameraLocalM'],3),'overlap',v['sharedPreviousPose'],flush=True)
    report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; same provider cluster and local ENU frame','modelSHA256':hashlib.sha256(a.model.read_bytes()).hexdigest(),'poses':rows,'excludedPoseIds':[v['id'] for v in excluded],'limits':'New holdout IDs fixed before depth matching; prior holdouts remain held out. Segmentation is approximate; original photos are not committed.'}
    (a.out/'poses.json').write_text(json.dumps(report,indent=2)+'\n')
 assert len(rows)==a.expected_photos and sum(q['role']=='holdout' for q in rows)==a.expected_holdouts
 print('Validated',len(rows),'poses,',sum(q['sharedPreviousPose'] for q in rows),'shared previous poses',flush=True)
if __name__=='__main__':main()
