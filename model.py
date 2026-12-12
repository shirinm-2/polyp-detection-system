import segmentation_models_pytorch as smp
from config import ENCODER_NAME, ENCODER_WEIGHTS

def build_model(pretrained=True):
    """U-Net segmentation model with a ResNet18 encoder."""
    return smp.Unet(
        encoder_name=ENCODER_NAME,
        encoder_weights=ENCODER_WEIGHTS if pretrained else None,
        in_channels=3,
        classes=1,
        activation=None,
    )
