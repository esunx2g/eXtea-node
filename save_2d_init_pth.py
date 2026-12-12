import os
import argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True)
parser.add_argument('--num_classes', type=int, default=10)
args = parser.parse_args()


if args.model == "vgg16":
    from model.vgg16_2D import VGG16_2D
    model = VGG16_2D(num_classes=args.num_classes)

elif args.model == "resnet50":
    from model.resnet50_2D import ResNet50_2D
    model = ResNet50_2D(num_classes=args.num_classes)

elif args.model == "efficientNetB0":
    from model.efficientNetB0_2D import EfficientNetB0_2D
    model = EfficientNetB0_2D(num_classes=args.num_classes)

elif args.model == "vit":
    from model.vit_2D import ViT_2D
    model = ViT_2D(num_classes=args.num_classes)

elif args.model == "swin":
    from model.swin_2D import Swin_2D
    model = Swin_2D(num_classes=args.num_classes)

elif args.model == "convNext":
    from model.convNext_2D import ConvNeXtT_2D
    model = ConvNeXtT_2D(num_classes=args.num_classes)

else:
    raise ValueError("Unknown model name")


save_dir = "initial_2d_pth"
os.makedirs(save_dir, exist_ok=True)

save_path = os.path.join(save_dir, f"{args.model}_2d_init.pth")
torch.save(model.state_dict(), save_path)

print(f"saved: {save_path}")