from ultralytics import RTDETR


if __name__ == "__main__":
    model = RTDETR("rt_detr_l_300e_coco.pt")  # load a pretrained model (recommended for training)