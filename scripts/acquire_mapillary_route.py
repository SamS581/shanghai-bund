"""Acquire the verified Nov 2026 pedestrian capture through the official read-only API.

Source assets stay in a separate non-Git directory. The app token is never
written to a manifest, logged or sent to image CDN URLs. Provider reconstruction
resources are for internal inspection; check their separate terms before sharing.
Requires Python 3 and Pillow for verifying the exact decoded dimensions.
"""
import argparse, concurrent.futures, hashlib, json, math, os, pathlib, time
from collections import defaultdict
from urllib.request import Request,urlopen
from urllib.parse import urlencode,urlparse
from urllib.error import HTTPError
from PIL import Image
P=pathlib.Path
BBOX="121.4840,31.2360,121.4885,31.2445"
SEQUENCES={"WS85oqDfABQcTmxRhGF0uv","aQPvSjIhoViJLgMOdcxnEp","q4a2U8eQ9TOWoP3ISYLvwf","J19YOmB2ALwDyWTMbxXF4l","lx69EJTLqfSDKd1MgbrtYo","IQpKGHf2E0LPNCTrkDoi48","5W8nLXjyAGcKgDbVI1otuY","rixFvqWNo7jd0RDzZCtH5b"}
FIELDS="id,geometry,computed_geometry,altitude,computed_altitude,computed_rotation,computed_compass_angle,camera_type,camera_parameters,atomic_scale,captured_at,width,height,sequence,mesh,sfm_cluster,thumb_original_url"
def api(path,params,token):
    req=Request("https://graph.mapillary.com/"+path+"?"+urlencode(params),headers={"Authorization":"OAuth "+token,"Accept":"application/json"})
    with urlopen(req,timeout=45) as r:return json.load(r)
def coords(row):
    lon,lat=(row.get("computed_geometry") or row["geometry"])["coordinates"]
    return (lon-121.48613)*111195*math.cos(math.radians(31.2397)),(31.2397-lat)*111195
def get_file(url,path):
    parsed=urlparse(url)
    if parsed.scheme!="https" or not parsed.hostname or not parsed.hostname.endswith((".fbcdn.net",".mapillary.com",".facebook.com")):
        raise ValueError("Unrecognized CDN host")
    temp=path.with_suffix(path.suffix+".part")
    with urlopen(Request(url),timeout=90) as response,temp.open("wb") as out:
        size=0
        while b:=response.read(1024*1024):
            size+=len(b)
            if size>80*1024*1024:raise ValueError("Resource too large")
            out.write(b)
    temp.replace(path)
def valid_image(path):
    try:
        with Image.open(path) as im:
            if im.size!=(7680,3840):return False
            im.verify()
        return True
    except (OSError,ValueError):return False
def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=P);p.add_argument("--catalog",type=P);p.add_argument("--download",action="store_true");p.add_argument("--all",action="store_true");p.add_argument("--skip-sequence",action="append",default=[]);p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    token=os.environ.get("MAPILLARY_CLIENT_TOKEN")
    if not token:raise SystemExit("Set MAPILLARY_CLIENT_TOKEN; no requests made.")
    a.output.mkdir(parents=True,exist_ok=True)
    if a.catalog:rows=json.loads(a.catalog.read_text())
    else:
        response=api("images",{"bbox":BBOX,"fields":"id,geometry,computed_geometry,captured_at,sequence,camera_type,width,height","limit":1000},token)
        if response.get("paging",{}).get("next"):raise RuntimeError("Catalog is paginated; narrow bounds before use.")
        rows=response["data"]
    rows=[r for r in rows if r.get("sequence") in SEQUENCES and r.get("camera_type")=="spherical"]
    rows.sort(key=lambda r:r["captured_at"])
    (a.output/"catalog.json").write_text(json.dumps(rows,indent=2)+"\n")
    selected=[r for r in rows if (a.all or -240<=coords(r)[1]<=330) and r["sequence"] not in a.skip_sequence]
    print(f"Catalog {len(rows)}; selected {len(selected)}",flush=True)
    if not a.download:return
    def fetch(r):
        id=str(r["id"]); jpg=a.output/(id+".jpg"); meta=a.output/(id+".json")
        if valid_image(jpg) and meta.exists():return id,"cached"
        for attempt in range(3):
            try:
                row=api(id,{"fields":FIELDS},token)
                if not row.get("thumb_original_url"):raise ValueError("Original not available")
                if not valid_image(jpg):get_file(row["thumb_original_url"],jpg)
                if not valid_image(jpg):raise ValueError("Original decode failed")
                clean={k:v for k,v in row.items() if k not in {"mesh","sfm_cluster","thumb_original_url"}}
                clean["resourceAvailability"]={k:bool(row.get(k)) for k in ("mesh","sfm_cluster","thumb_original_url")}
                clean["sourceLink"]="https://www.mapillary.com/app/?pKey="+id
                clean["image"]={"bytes":jpg.stat().st_size,"sha256":hashlib.sha256(jpg.read_bytes()).hexdigest()}
                meta.write_text(json.dumps(clean,indent=2)+"\n")
                return id,"verified"
            except Exception as e:
                # No raw exceptions, URL or headers are logged.
                why=type(e).__name__+(" "+str(e.code) if isinstance(e,HTTPError) else "")
                if isinstance(e,HTTPError) and e.code in (401,403,429):return id,why
                time.sleep(2*(attempt+1))
        return id,why
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,min(a.workers,4))) as pool:
        for future in concurrent.futures.as_completed([pool.submit(fetch,r) for r in selected]):
            id,status=future.result();results.append((id,status));print(id,status,flush=True)
    (a.output/"acquisition-results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(f"Validated {sum(s in ('verified','cached') for _,s in results)} of {len(selected)}",flush=True)
if __name__=="__main__":main()
