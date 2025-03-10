## Overview
For our digital chessboard workflow, we aim to train a YOLO-based machine learning model to detect chessboard pieces accurately from digital images, specifically Chess.com boards captured through photos or screenshots.

## Dataset Composition

### Research & Justification for Dataset Proportions
To ensure our dataset represents real-world usage, we conducted a deep analysis of Chess.com’s most popular board themes. Based on Chess.com user data, forum discussions, and community insights, we found that **over 90% of players** use a small selection of predefined board themes. Our dataset proportions are directly based on this research:

- **Classic Green (35%)**: The most widely used board, the default choice for most users.
- **Brown (20%)**: A widely chosen flat brown theme mimicking wood.
- **Dark Wood (15%)**: A highly popular wood-textured theme.
- **Blue (8%)**: A commonly used alternative for contrast and visibility.
- **Icy Sea (8%)**: A sleek, modern choice, preferred by blitz players.
- **Tournament Dark Green (5%)**: Resembles classic tournament boards.
- **High-Contrast B&W (3%)**: Ensures visibility under extreme contrast conditions.
- **Glass (3%)**: A niche but recognized transparent board design.
- **Bubblegum (2%)**: A vibrant, less serious choice used by streamers and casual players.
- **Lolz (1%)**: A rare, high-contrast black/grey board that presents unique challenges.

### Addressing the **Black/Grey Issue**
During our research, we identified a potential issue with dark-themed boards, especially those using **grey pieces instead of pure black and white** (e.g., **Lolz and Black themes**). Unlike human players, who instinctively categorize the lightest pieces as "white" and the darkest as "black," YOLO lacks this built-in assumption. This means that grey pieces could be misclassified as a separate category rather than being mapped to black or white.

To **mitigate this issue**, we are:
1. **Minimizing exposure**: Only 1% (10 images) of the dataset includes these ambiguous themes to provide slight exposure without overwhelming the model.
2. **Maintaining clear labeling**: All dark pieces, regardless of their exact shade, will be consistently labeled as `black`, and all light pieces will be labeled as `white`.
3. **Relying on contrast-based learning**: Through proper augmentation and training balance, YOLO will learn to generalize that "lighter" pieces are always white and "darker" pieces are always black, regardless of minor shade differences.

### Final Dataset Breakdown
| Theme Name                 | # Images | Source Type                               |
|----------------------------|----------|-------------------------------------------|
| **Classic Green (default)**| **350**  | Camera (280), Screenshots (70)            |
| **Brown (Flat, Classic Pieces)** | **200** | Camera (160), Screenshots (40) |
| **Icy Sea**                | **80**   | Camera (65), Screenshots (15)             |
| **Dark Wood (Walnut)**     | **150**  | Camera (120), Screenshots (30)            |
| **High-Contrast (B&W)**    | **100**  | Camera (80), Screenshots (20)             |
| **Tournament (Dark Green)**| **50**   | Camera (40), Screenshots (10)             |
| **Glass Pieces**           | **30**   | Camera (24), Screenshots (6)              |
| **Bubblegum**              | **20**   | Camera (16), Screenshots (4)              |
| **Lolz (Dark/grey)**       | **10**   | Camera (8), Screenshots (2)               |
| **Wood (Flat Brown)**      | **150**  | Camera (110), Screenshots (40)            |
| **Total**                  | **1000** |                                           |

We prioritize camera-taken photos because they represent real-world variations such as lighting, glare, angles, and reflections.

## Recommended Dataset Size

To achieve our target accuracy (≥ 95% chessboard detection and ≥ 90% piece detection), our dataset should be split as follows:

| Dataset Split | Minimum Recommended | Ideal |
|---------------|----------------------|-------|
| Training Set  | 700                  | 800   |
| Validation Set| 200                  | 150   |
| Test Set      | 100                  | 50    |
| **Total**     | **1000 images**      | **1000 images** |

## Labeling Strategy
We are using **Roboflow** for annotation, which allows us to efficiently label and manage our dataset while ensuring consistency across different board themes and piece types.
- We will label individual chess pieces with bounding boxes on **full chessboard images**.
- Our labels will include:
  - `white_pawn`, `white_rook`, `white_knight`, `white_bishop`, `white_queen`, `white_king`
  - `black_pawn`, `black_rook`, `black_knight`, `black_bishop`, `black_queen`, `black_king`

## Data Augmentation

We will use augmentation techniques to automatically simulate image quality variations such as:

- **Perspective transformations** (angled photographs)
- **Brightness and contrast adjustments** (lighting variations)
- **Blur and noise** (lower-quality captures)

This effectively increases our dataset size by approximately 3–4 times, significantly enhancing model generalization.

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
- Collect our initial images based on the above table (total 1000).
- Set up the augmentation pipeline using Albumentations.
- Train the YOLO model and export it to CoreML for integration into our iOS application.
- Continuously validate the model’s performance and improve based on user feedback.


