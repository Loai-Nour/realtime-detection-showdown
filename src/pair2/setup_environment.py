"""External work directory. Set PAIR2_WORK before running any stage."""
import os, sys, subprocess, json, hashlib, zipfile, urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("PAIR2_WORK", "/kaggle/working/pair2" if Path("/kaggle").exists() else Path.cwd() / "runs")).resolve()
MODEL = ROOT / "model"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
WEIGHTS = ROOT / "small.pth"
COMMIT = "55fefaaed7efe2a5f72d0a18fd4e05965e35c292"
DRIVE = "1jDAVxblqRPEWed7Hxm6GwcEl7zn72U6z"
COCO = Path(os.getenv("COCO_ROOT", ROOT / "coco")).resolve()
KITTI = Path(os.getenv("KITTI_ROOT", "/kaggle/working/kitti-showdown/coco")).resolve()
sys.path.insert(0, str(MODEL))

def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2), encoding="utf8")
    print(obj)

def clone():
    if not MODEL.exists():
        subprocess.run(["git","clone","https://github.com/RT-DETRs/RT-DETRv4.git",str(MODEL)],check=True)
        subprocess.run(["git","-C",str(MODEL),"checkout",COMMIT],check=True)
    if subprocess.check_output(["git","-C",str(MODEL),"rev-parse","HEAD"],text=True).strip()!=COMMIT:
        raise RuntimeError("Use a fresh PAIR2_WORK for the pinned upstream release")

def checkpoint():
    import torch, torchvision
    if not WEIGHTS.exists():
        import gdown
        temp=ROOT/"small.tmp"
        gdown.download(id=DRIVE,output=str(temp))
        temp.replace(WEIGHTS)
    expected="238a3f6537bf3b75b55e73f91f9d4cec8d21259b4908b3f21896f3e038b5a3ee"
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()!=expected:
        raise ValueError("Checkpoint differs from the Pair 2 Google Drive download")
    state=torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    weights=state["ema"]["module"] if "ema" in state else state["model"]
    assert len(weights)>100
    digest=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    save("environment.json",dict(python=sys.version,torch=str(torch.__version__),vision=str(torchvision.__version__),
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        commit=COMMIT,drive_id=DRIVE,sha256=digest,source="ema" if "ema" in state else "model"))
    (OUT/"versions.txt").write_bytes(subprocess.check_output([sys.executable,"-m","pip","list","--format=freeze"]))

def coco():
    ann="annotations/instances_val2017.json"
    for name,url in [("ann17","annotations/annotations_trainval2017.zip"),("val17","zips/val2017.zip")]:
        ready=(COCO/ann).is_file() if name=="ann17" else len(list((COCO/"val2017").glob("*.jpg")))==5000
        if ready:
            continue
        path=ROOT/(name+".zip")
        if not zipfile.is_zipfile(path):
            urllib.request.urlretrieve("https://s3.amazonaws.com/images.cocodataset.org/"+url,path)
        with zipfile.ZipFile(path) as z:
            z.extractall(COCO,[ann] if name=="ann17" else None)
    data=json.loads((COCO/ann).read_bytes())
    assert len(data["images"])==5000 and len(data["annotations"])==36781 and len(data["categories"])==80
    assert all((COCO/"val2017"/i["file_name"]).is_file() for i in data["images"])
    print("Verified COCO val2017, 5000 images")

if __name__=="__main__":
    for step in sys.argv[1:]:
        {"clone":clone,"checkpoint":checkpoint,"coco":coco}[step]()
