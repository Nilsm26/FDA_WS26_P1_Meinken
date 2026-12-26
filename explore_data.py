# Step 1: Explore the data

# import
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from collections import Counter

# The path to the chest_xray folder is given when we start the script,
# so no personal path is written in the code.
data_dir = Path(sys.argv[1])

# Q1: How many images are there per split and class?
# Every image is one .jpeg file - counting the files in each folder.
for split in ["train", "val", "test"]:
    for label in ["NORMAL", "PNEUMONIA"]:
        images = list((data_dir / split / label).glob("*.jpeg"))
        print(split, label, len(images))

# Show four training images of each class.
plt.figure(figsize=(12, 6))
position = 1
for label in ["NORMAL", "PNEUMONIA"]:
    images = sorted((data_dir / "train" / label).glob("*.jpeg"))
    for image in images[:4]:
        plt.subplot(2, 4, position)  # 2 rows, 4 columns
        plt.imshow(Image.open(image).convert("L"), cmap="gray")
        plt.title(label)
        position = position + 1

# Save for the report.
Path("results").mkdir(exist_ok=True)
plt.savefig("results/examples.png")

# Q2: Do sizes, aspect ratios or color modes differ??
# open every training image and write down its size and color mode.
for label in ["NORMAL", "PNEUMONIA"]:
    widths = []
    heights = []
    ratios = []
    modes = []
    for path in (data_dir / "train" / label).glob("*.jpeg"):
        image = Image.open(path)
        widths.append(image.width)
        heights.append(image.height)
        ratios.append(image.width / image.height)
        modes.append(image.mode)  # "L" = grayscale, "RGB" = colour

    print(label)
    print("  mean width:", np.mean(widths))
    print("  mean height:", np.mean(heights))
    print("  mean aspect ratio:", np.mean(ratios))
    print("  colour images:", modes.count("RGB"))

# Q3: How many images are there per patient?
# patient is written at the beginning of the file name.
# patient IM-0117
def get_patient(name):
    if name.startswith("person"):
        return name.split("_")[0]               # person123
    if name.startswith("NORMAL2"):
        return "-".join(name.split("-")[:3])    # NORMAL2-IM-1423
    return "-".join(name.split("-")[:2])        # IM-0117

for label in ["NORMAL", "PNEUMONIA"]:
    patients = []
    for path in (data_dir / "train" / label).glob("*.jpeg"):
        patients.append(get_patient(path.name))

    images_per_patient = Counter(patients)
    print(label)
    print("  patients:", len(images_per_patient))
    print("  mean images per patient:", np.mean(list(images_per_patient.values())))
    print("  most images of one patient:", max(images_per_patient.values()))

#Q5 & Q6: Are the classes balanced?
# A classifier that always predicts the larger class is right
# for exactly the share of images that belong to this class.
normal = len(list((data_dir / "train" / "NORMAL").glob("*.jpeg")))
pneumonia = len(list((data_dir / "train" / "PNEUMONIA").glob("*.jpeg")))
print("majority class accuracy:", pneumonia / (normal + pneumonia))

# Q7: How much does one validation image count? - folder val
# With only 16 images, a single mistake changes the accuracy a lot.
val_images = len(list((data_dir / "val").glob("*/*.jpeg")))
print("validation images:", val_images)
print("change per image:", 1 / val_images)