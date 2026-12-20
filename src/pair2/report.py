import csv, json, shutil
from setup_environment import OUT, ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(name):
    f=OUT/(name+".json")
    return json.loads(f.read_text()) if f.exists() else {}

a=read("coco")
b=read("test")
bench=read("benchmark")
env=read("environment")
rows=[["dataset","source","AP50","AP50-95","parameters","MB","FPS","GPU"],
      ["COCO val2017","Official release",67.1,49.8,"","","",""]]
for name,data,extra in [("COCO val2017",a,{}),("KITTI test",b,bench)]:
    rows.append([name,"Measured" if data else "Not run",data.get("AP50",""),data.get("AP",""),
                 *[extra.get(k,"") for k in ("parameters","MB","fps")],extra.get("gpu",env.get("gpu","")) if data else ""])
local=read("local_benchmark")
if local and b:
    rows[-1][4:6]=[local["parameters"],local["MB"]]
    rows.append(["KITTI timing","Local only","","","","",local["fps"],local["gpu"]])
arch=read("architecture")
if arch and not bench and not local:
    rows.append(["8-class architecture","Untrained FP32","","",arch["parameters"],arch["MB"],"",""])
with (OUT/"results.csv").open("w",newline="") as f: csv.writer(f).writerows(rows)
if a:
    delta=a["AP"]-49.8
    note=(f"On all 5,000 COCO val2017 images the released student scored {a['AP']:.3f} AP, "
          f"a difference of {delta:+.3f} points from 49.8. "
          "We evaluated the released weights without retraining, so a shorter training schedule cannot explain the difference. "
          + ("The two scores agree at the precision published by the authors." if abs(delta)<.05 else
             "Check the EMA weights, image resizing and evaluator versions before attributing the gap to any one cause."))
    (OUT/"comparison.md").write_text(note)
    print(note)
    (OUT/"plots").mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(6,3))
    bars=ax.barh(["Release","Pair 2"],[49.8,a["AP"]],color=["#475569","#008574"])
    ax.bar_label(bars,fmt="%.2f",padding=5)
    ax.set(xlim=(0,100),xlabel="Box AP at IoU 0.50 to 0.95",title="RT-DETRv4-S on COCO val2017")
    fig.tight_layout()
    fig.savefig(OUT/"plots/coco.png",dpi=150)
history=ROOT/"training/log.txt"
if b and history.is_file():
    records=[json.loads(line) for line in history.read_text().splitlines() if line]
    points=[(r["epoch"]+1,100*r["test_coco_eval_bbox"][0],100*r["test_coco_eval_bbox"][1]) for r in records]
    with (OUT/"validation.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["epoch","validation_AP","validation_AP50"])
        writer.writerows(points)
    epochs,ap,ap50=zip(*points)
    fig,ax=plt.subplots(figsize=(7,4))
    for series,color,label in [(ap50,"#008574","AP50"),(ap,"#334b80","AP50–95")]:
        ax.plot(epochs,series,"o-",color=color,label=label,linewidth=2)
        for x,y in zip(epochs,series):
            ax.annotate(f"{y:.1f}",(x,y),xytext=(0,7),textcoords="offset points",ha="center",color=color)
    ax.set(xticks=epochs,xlabel="Epoch",ylabel="Box AP (points)",ylim=(0,min(105,max(ap50)+16)),title="RT-DETRv4-S on KITTI validation")
    ax.legend(loc="lower right",ncol=2)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    (OUT/"plots").mkdir(exist_ok=True)
    fig.savefig(OUT/"plots/kitti-validation.png",dpi=160)
print(shutil.make_archive(str(ROOT/"pair2-results"),"zip",OUT))
