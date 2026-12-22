from setup_environment import coco
if __name__=="__main__":
    coco()
    from common import evaluate
    evaluate("coco")
