NASAL_BASE_INDEX = 33          # assumption 5
LEFT_EYE_OUTER = 36          # 0-indexed 68-point scheme, for inter-ocular distance
RIGHT_EYE_OUTER = 45

IMAGE_SIZE: int = 112
IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]   # check against POSTER's transforms
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]