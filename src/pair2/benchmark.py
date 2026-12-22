import time
import sys
from common import load, torch, save, ROOT, YAMLConfig, config

def architecture():
    # Measured independently of training. Never use this file for inference.
    model=YAMLConfig(config("train")).model.eval()
    path=ROOT/"untrained"/"kitti-student.pth"
    path.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(),path)
    save("architecture.json",dict(parameters=sum(p.numel() for p in model.parameters()),
         MB=path.stat().st_size/1e6,classes=8,source="untrained FP32 architecture only"))

@torch.no_grad()
def benchmark():
    gpu=torch.cuda.get_device_name(0)
    local="--local" in sys.argv
    if "T4" not in gpu and not local:
        raise RuntimeError(f"Team comparison requires a T4, found {gpu}")
    if "--student" in sys.argv:
        cfg=YAMLConfig(config("test"))
        weights=sys.argv[sys.argv.index("--student")+1]
        cfg.model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    else:
        cfg=load("test")
    model=cfg.model.eval()
    params=sum(p.numel() for p in model.parameters())
    file=ROOT/"kitti-student.pth"
    torch.save(model.state_dict(),file)
    model=model.deploy().eval().cuda()
    x=torch.rand(1,3,640,640,device="cuda")
    for _ in range(30): model(x)
    torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(200): model(x)
    torch.cuda.synchronize()
    fps=200/(time.perf_counter()-start)
    save("local_benchmark.json" if local else "benchmark.json",dict(gpu=gpu,fps=fps,parameters=params,MB=file.stat().st_size/1e6,
         protocol="FP32 deployed forward only, 640 square, batch 1, 30 warmup, 200 timed"))

if __name__=="__main__":
    if "--architecture" in sys.argv: architecture()
    else: benchmark()
