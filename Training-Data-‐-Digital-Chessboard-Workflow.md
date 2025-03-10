# Training Data - Digital Chessboard Workflow 

## Overview
For our digital chessboard workflow, we aim to train a YOLO-based machine learning model to detect chessboard pieces accurately from digital images, specifically Chess.com boards captured through photos, screenshots, or digital exports.

## Dataset Composition

To closely match our primary use-case scenario, we’ll structure our dataset as follows:

| Image Type                                         | Recommended Proportion |
|----------------------------------------------------|------------------------|
| Camera-taken photos of Chess.com screens           | **70%**                |
| Screenshots directly from Chess.com                | **20%**                |
| Digital PNG exports from Chess.com (clean images)  | **10%**                |

We prioritize camera-taken photos because they realistically capture variations such as lighting, glare, angles, and reflections that our users will encounter.

## Recommended Dataset Size

To achieve our target accuracy (≥ 95% chessboard detection and ≥ 90% piece detection), our dataset should be:

| Dataset Split | Minimum Recommended | Ideal |
|---------------|----------------------|-------|
| Training Set  | 500                  | 1000  |
| Validation Set| 100                  | 200   |
| Test Set      | 50                   | 100   |
| **Total**     | **650 images**       | **1300 images** |

## Labeling Strategy
- We will label individual chess pieces with bounding boxes on **full chessboard images**.
- Our labels will include:
  - `white_pawn`, `white_rook`, `white_knight`, `white_bishop`, `white_queen`, `white_king`
  - `black_pawn`, `black_rook`, `black_knight`, `black_bishop`, `black_queen`, `black_king`

## Data Augmentation

We will use augmentation techniques to automatically simulate image quality variations such as:

- **Perspective transformations** (angled photographs)
- **Brightness and contrast adjustments** (lighting variations)
- **Blur and noise** (lower-quality captures)

This will effectively increase our dataset size by approximately 50-100%, significantly reducing the manual data collection required.

### Augmentation Pipeline (Python example)
```python
import albumentations as A
import cv2

augmentation_pipeline = A.Compose([
    A.Perspective(scale=(0.05, 0.1), p=0.6),
    A.RandomBrightnessContrast(p=0.7),
    A.GaussianBlur(blur_limit=(3, 7), p=0.4),
    A.GaussNoise(var_limit=(10, 30), p=0.3),
    A.Rotate(limit=10, p=0.5),
    A.RandomCrop(width=700, height=700, p=0.2),
])

# Usage example:
image = cv2.imread('original_image.png')
augmented = augmentation_pipeline(image=image)['image']
cv2.imwrite('augmented_image.png', augmented)
```

## Roles and Responsibilities

| Our Role                                     | Augmentation’s Role                      |
| -------------------------------------------- | ---------------------------------------- |
| Capture and label original Chess.com images  | Generate realistic image variations      |
| Set augmentation parameters                  | Automatically simulate quality variations |
| Periodically validate augmented images       | Efficiently create diverse training examples |

## Next Steps
- Collect our initial images (ideally at least 500).
- Set up the augmentation pipeline using tools like Albumentations.
- Train the YOLO model and export it to CoreML for integration into our iOS application.
- Continuously validate the model’s performance and improve based on user feedback.

