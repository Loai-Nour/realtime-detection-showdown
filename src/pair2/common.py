import os, json, random
import torch, yaml
from setup_environment import MODEL, ROOT, OUT, WEIGHTS, COCO, KITTI, Path, save
from engine.core import YAMLConfig as OfficialConfig, yaml_utils

class YAMLConfig(OfficialConfig):
    @property
    def model(self):
        model=super().model
        # This upstream commit caches CPU positional tensors as plain attributes.
        # Move them with .to() without adding keys to the released state dict.
        encoder=model.encoder
        for name,value in list(vars(encoder).items()):
            if name.startswith("pos_embed") and torch.is_tensor(value):
                delattr(encoder,name)
                encoder.register_buffer(name,value,persistent=False)
        return model

BEST=ROOT/"training"/"best_stg1.pth"
def verify_kitti():
    ids=[f"{i:06}" for i in range(7481)]
    random.Random(42).shuffle(ids)
    names="Car Van Truck Pedestrian Person_sitting Cyclist Tram Misc".split()
    for split,expected,boxes in [("test",ids[:746],4075),("valid",ids[746:2241],8185),("train",ids[2241:],28307)]:
        folder=KITTI/split
        data=json.loads((folder/"_annotations.coco.json").read_bytes())
        assert [Path(im["file_name"]).stem for im in data["images"]]==expected, split
        assert all((folder/im["file_name"]).is_file() for im in data["images"])
        assert len(data["annotations"])==boxes
        assert [(c["id"],c["name"]) for c in data["categories"]]==list(enumerate(names,1))
        # Derived views only. The team's original categories and images remain untouched.
        for c in data["categories"]: c["id"]-=1
        for a in data["annotations"]:
            assert 1<=a["category_id"]<=8
            a["category_id"]-=1
        (ROOT/(split+".json")).write_text(json.dumps(data))
        print(split,len(expected),boxes)

def config(stage):
    cfg=yaml_utils.load_config(str(MODEL/"configs/rtv4/rtv4_hgnetv2_s_coco.yml"),{})
    cfg.pop("__include__",None)
    cfg.pop("teacher_model",None)
    cfg["HGNetv2"]["pretrained"]=False
    cfg["output_dir"]=str(ROOT/("training" if stage=="train" else stage))
    batch=int(os.getenv("PAIR2_BATCH","2" if os.name=="nt" else "8"))
    if stage!="coco":
        yaml_utils.merge_dict(cfg,yaml.safe_load((Path(__file__).parent/"configs/kitti.yml").read_text()))
    for key,split in [("train_dataloader","train"),("val_dataloader","test" if stage=="test" else "valid")]:
        dl=cfg[key]
        dl.update(total_batch_size=batch,num_workers=0 if os.name=="nt" else 2)
        if stage=="coco":
            if key=="train_dataloader": continue
            folder,ann=COCO/"val2017",COCO/"annotations/instances_val2017.json"
        else:
            folder,ann=KITTI/split,ROOT/(split+".json")
        dl["dataset"].update(img_folder=str(folder),ann_file=str(ann))
    path=OUT/(stage+".yml")
    path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf8")
    return str(path)

def load(stage):
    cfg=YAMLConfig(config(stage))
    state=torch.load(WEIGHTS if stage=="coco" else BEST,map_location="cpu",weights_only=True)
    cfg.model.load_state_dict(state["ema"]["module"] if "ema" in state else state["model"],strict=True)
    return cfg

def evaluate(stage):
    from engine.solver import TASKS
    from engine.solver.det_engine import evaluate as official
    from engine.misc import dist_utils
    dist_utils.setup_distributed(0,"builtin",seed=42)
    cfg=YAMLConfig(config(stage),resume=str(WEIGHTS if stage=="coco" else BEST))
    solver=TASKS["detection"](cfg)
    solver.eval()
    model=solver.ema.module if solver.ema else solver.model
    stats,_=official(model,solver.criterion,solver.postprocessor,solver.val_dataloader,solver.evaluator,solver.device)
    ap,ap50,ap75=stats["coco_eval_bbox"][:3]
    assert 0<=ap<=1 and 0<=ap50<=1
    save(stage+".json",dict(AP=100*ap,AP50=100*ap50,AP75=100*ap75,stats=stats))
    dist_utils.cleanup()
