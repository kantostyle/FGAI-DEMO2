import torch
import timm

EMOTIONS = [
    "happy",
    "neutral",
    "sadness",
    "anger",
    "panic"
]

def load_models():

    models = []

    # =====================================================
    # ConvNeXt Tiny
    # =====================================================

    convnext = timm.create_model(
        "convnext_tiny",
        pretrained=False,
        num_classes=len(EMOTIONS)
    )

    convnext.load_state_dict(
        torch.load(
            "models/convnext_tiny.pth",
            map_location="cpu"
        )
    )

    convnext.eval()

    models.append(convnext)

    # =====================================================
    # EfficientNet B0
    # =====================================================

    efficientnet = timm.create_model(
        "efficientnet_b0",
        pretrained=False,
        num_classes=len(EMOTIONS)
    )

    efficientnet.load_state_dict(
        torch.load(
            "models/efficientnet_b0.pth",
            map_location="cpu"
        )
    )

    efficientnet.eval()

    models.append(efficientnet)

    # =====================================================
    # MaxViT Tiny
    # =====================================================

    maxvit = timm.create_model(
        "maxvit_tiny_tf_224",
        pretrained=False,
        num_classes=len(EMOTIONS)
    )

    maxvit.load_state_dict(
        torch.load(
            "models/maxvit_tiny.pth",
            map_location="cpu"
        )
    )

    maxvit.eval()

    models.append(maxvit)

    return models