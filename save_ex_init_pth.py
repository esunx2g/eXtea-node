import os
import argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True)
parser.add_argument('--num_classes', type=int, default=10)
args = parser.parse_args()


# ------ EX Model Selection ------
if args.model == "vgg16":
    from model.vgg16_ex import VGG16_EX
    model = VGG16_EX(num_classes=args.num_classes)

elif args.model == "resnet50":
    from model.resnet50_ex import ResNet50_EX
    model = ResNet50_EX(num_classes=args.num_classes)

elif args.model == "efficientNetB0":
    from model.efficientNetB0_ex import EfficientNetB0_EX
    model = EfficientNetB0_EX(num_classes=args.num_classes)

elif args.model == "vit":
    from model.vit_ex import ViT_EX
    model = ViT_EX(num_classes=args.num_classes)

elif args.model == "swin":
    from model.swin_ex import Swin_EX
    model = Swin_EX(num_classes=args.num_classes)

elif args.model == "convNext":
    from model.convNext_ex import ConvNeXtT_EX
    model = ConvNeXtT_EX(num_classes=args.num_classes)

else:
    raise ValueError("Unknown model name")


# ------ Load 2D Best Model ------
src_path = os.path.join(
    "./embedding_results",
    f"{args.model}_2D",
    "best_model.pth"
)

if not os.path.exists(src_path):
    raise FileNotFoundError(
        f"2D best_model.pth not found: {src_path}"
    )

state_dict = torch.load(src_path, map_location="cpu")

# 2D best_model.pth가 EX 모델에 들어가는지 검증
model.load_state_dict(state_dict, strict=True)


# ------ Save EX Init PTH ------
save_dir = "initial_ex_pth"
os.makedirs(save_dir, exist_ok=True)

save_path = os.path.join(save_dir, f"{args.model}_ex_init.pth")
torch.save(model.state_dict(), save_path)

print(f"loaded 2D best model from: {src_path}")
print(f"saved EX init pth: {save_path}")