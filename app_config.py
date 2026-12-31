import os

# Dataset directories (update these if your folders are elsewhere)
DATASET_ROOT = os.path.join("dataset")
TRAIN_DIR = os.path.join(DATASET_ROOT, "train")
TEST_DIR = os.path.join(DATASET_ROOT, "test")

# Model and preprocessing settings
IMG_SIZE = (224, 224)
# Keep 32 so train steps stay around 36666 for current dataset size.
BATCH_SIZE = 64
EPOCHS = 7
MODEL_PATH = "suspicious_activity_model.h5"

# Final classes expected by model
TARGET_CLASSES = ["Fighting", "Shooting", "Normal","Thefting"]

# Custom mapping from folder name -> target class
# Add extra activity folders here and map them to "Normal"
CLASS_MAPPING = {
    "Abuse": "Fighting",
    "Assault": "Fighting",
    "Burglary": "Thefting",
    "Fighting": "Fighting",
    "NormalVideos": "Normal",
    "Robbery": "Thefting",
    "Shooting": "Shooting",
    # "Theft": "Thefting",
    "Shoplifting": "Thefting",
    "Stealing": "Thefting",
    "Vandalism": "Thefting",
}