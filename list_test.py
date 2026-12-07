import boto3
from botocore import UNSIGNED
from botocore.config import Config

s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED), region_name="us-west-2")
base = "datasets/av2/motion-forecasting/"
for prefix in [base, base + "train/"]:
    r = s3.list_objects_v2(Bucket="argoverse", Prefix=prefix, Delimiter="/", MaxKeys=5)
    print(prefix)
    for p in r.get("CommonPrefixes", []):
        print("  ", p["Prefix"])
