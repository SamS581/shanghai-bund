"""Decode the documented MapillaryJS mesh PBF format and report aggregate topology.
Raw meshes are external provider data and must remain outside the repository.
See https://github.com/mapillary/mapillary-js/blob/main/src/api/Common.ts
and GraphConverter.mesh for camera-space scale conventions.
"""
import argparse,json,struct,zlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
def decode_mesh(path):
    d=path.read_bytes();i=0;vertices=[];faces=[]
    def varint():
        nonlocal i
        n=s=0
        while i<len(d):
            a=d[i];i+=1;n|=(a&127)<<s
            if a<128:return n
            s+=7
            if s>63:raise ValueError("Invalid varint")
        raise ValueError("Truncated varint")
    while i<len(d):
        tagwire=varint();tag=tagwire>>3;wire=tagwire&7
        if tag==1 and wire==5:
            vertices.append(struct.unpack_from("<f",d,i)[0]);i+=4
        elif tag==2 and wire==0:faces.append(varint())
        else:raise ValueError("Unexpected protobuf field")
    v=np.array(vertices).reshape(-1,3);f=np.array(faces).reshape(-1,3)
    if not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):raise ValueError("Invalid geometry")
    return v,f
def main():
    p=argparse.ArgumentParser();p.add_argument("cache",type=Path);p.add_argument("report",type=Path);a=p.parse_args()
    sample="1888609395834269";m=json.loads((a.cache/(sample+".json")).read_text())
    cl=json.loads(zlib.decompress((a.cache/(m["sequence"]+".cluster")).read_bytes()))[0];s=min(cl["shots"].values(),key=lambda q:abs(q["capture_time"]-m["captured_at"]/1000))
    R=Rotation.from_rotvec(s["rotation"]).as_matrix();C=-R.T@np.array(s["translation"])
    v,f=decode_mesh(a.cache/(sample+".mesh"));scale=m["atomic_scale"];xyz=(v/scale)@R+C
    tree=cKDTree([point["coordinates"] for point in cl["points"].values()]);dist,_=tree.query(xyz[8:])
    aggregate=[]
    for path in sorted(a.cache.glob("*.mesh")):
        w,tri=decode_mesh(path);aggregate.append((len(w),len(tri)))
    out={"source":"Mapillary API raw mesh diagnostic (no provider binary or vertices redistributed).",
         "meshCount":len(aggregate),"totalVertices":sum(x for x,y in aggregate),"totalTriangles":sum(y for x,y in aggregate),
         "sample":{"imageId":sample,"vertices":len(v),"triangles":len(f),"distanceQuantilesM":np.quantile(np.linalg.norm(v/scale,axis=1),[0,.1,.5,.9,1]).tolist(),
                   "nearestSparsePointMedianM":float(np.median(dist)),"fractionWithinOneCmOfSparsePoint":float(np.mean(dist<.01))},
         "limits":"Provider mesh includes interpolated/synthetic vertices. Nearest point is not independent validation of surface accuracy. Raw data not suitable as a complete high-quality mesh without further reconstruction."}
    a.report.write_text(json.dumps(out,indent=2)+"\n");print(out)
if __name__=="__main__":main()
