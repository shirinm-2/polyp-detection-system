from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TRAIN_IMAGES = DATA_DIR / "images"
TRAIN_MASKS = DATA_DIR / "masks"

IMAGE_SIZE = 256
BATCH_SIZE = 2
EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
VALIDATION_SPLIT = 0.15
RANDOM_SEED = 42
NUM_WORKERS = 0

ENCODER_NAME = "resnet18"
ENCODER_WEIGHTS = "imagenet"
MODEL_PATH = ROOT / "polyp_unet_resnet18_best.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
