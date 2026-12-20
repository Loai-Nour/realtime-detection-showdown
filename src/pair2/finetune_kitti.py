import sys
from common import WEIGHTS,OUT,config,verify_kitti,YAMLConfig
from engine.misc import dist_utils
from engine.solver import TASKS
if __name__=="__main__":
    verify_kitti()
    path=config("train")
    if "--prepare" not in sys.argv:
        assert (OUT/"coco.json").is_file(),"Complete Part A first"
        dist_utils.setup_distributed(0,"builtin",seed=42)
        cfg=YAMLConfig(path,tuning=str(WEIGHTS),use_amp=True,device="cuda")
        TASKS["detection"](cfg).fit()
        dist_utils.cleanup()
