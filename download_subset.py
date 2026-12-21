import os
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

BUCKET = "argoverse"
BASE = "datasets/av2/motion-forecasting/"
SPLITS = {"train": 5000, "val": 1000}
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED, max_pool_connections=16), region_name="us-west-2")

def list_scenarios(split, n):
    out = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{BASE}{split}/", Delimiter="/"):
        for p in page.get("CommonPrefixes", []):
            out.append(p["Prefix"])
            if len(out) >= n:
                return out
    return out

def fetch(prefix):
    sid = prefix.rstrip("/").split("/")[-1]
    split = prefix.split("/")[-3]
    d = os.path.join("data", split, sid)
    os.makedirs(d, exist_ok=True)
    for name in (f"scenario_{sid}.parquet", f"log_map_archive_{sid}.json"):
        path = os.path.join(d, name)
        if not os.path.exists(path):
            s3.download_file(BUCKET, prefix + name, path)

for split, n in SPLITS.items():
    prefixes = list_scenarios(split, n)
    print(split, len(prefixes), "scenarios")
    with ThreadPoolExecutor(8) as ex:
        list(tqdm(ex.map(fetch, prefixes), total=len(prefixes)))
print("DONE")
