#!/bin/bash

set -e  # exit on error

# =========================
# CONFIG (EDIT THIS)
# =========================
IMAGENET_USER="Eric1234321"
IMAGENET_PASS="xiaodigua3334"

VAL_URL="https://www.image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar
DEVKIT_URL="https://www.image-net.org/data/ILSVRC/2012/ILSVRC2012_devkit_t12.tar.gz"

# =========================
# STEP 1: Download
# =========================
echo "Downloading ImageNet validation set..."

wget --user=$IMAGENET_USER --password=$IMAGENET_PASS $VAL_URL
wget --user=$IMAGENET_USER --password=$IMAGENET_PASS $DEVKIT_URL

# =========================
# STEP 2: Extract
# =========================
echo "Extracting files..."

mkdir -p ILSVRC2012_img_val
tar -xvf ILSVRC2012_img_val.tar -C ILSVRC2012_img_val

mkdir -p ILSVRC2012_devkit_t12
tar -xvf ILSVRC2012_devkit_t12.tar.gz -C .

# =========================
# STEP 3: Prepare validation structure
# =========================
echo "Organizing validation images..."

mkdir -p val

# Move images to val folder temporarily
mv ILSVRC2012_img_val/*.JPEG val/

# Get ground truth labels
LABEL_FILE="ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt"

# Synset mapping (you need this file)
wget -O synset_words.txt https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt

# Alternative: official synset mapping
wget -O synset_mapping.txt https://raw.githubusercontent.com/pytorch/vision/main/torchvision/datasets/imagenet.py

# Instead, use standard mapping file:
wget -O synset.txt https://raw.githubusercontent.com/pytorch/examples/main/imagenet/imagenet_class_index.json

# Better: use official mapping
wget -O map_clsloc.txt https://raw.githubusercontent.com/formigone/tf-imagenet/master/synset.txt

# =========================
# Build class folders
# =========================

echo "Creating class folders..."

# Official synset list (1000 classes)
wget -O synsets.txt https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt

# Actually correct synset mapping:
wget -O imagenet1000_clsid_to_synset.txt https://raw.githubusercontent.com/pytorch/vision/main/torchvision/datasets/imagenet.py

# Best approach: use known mapping
wget -O synset_map.txt https://raw.githubusercontent.com/formigone/tf-imagenet/master/synset.txt

# Clean approach: use standard mapping file
wget -O map.txt https://raw.githubusercontent.com/pytorch/examples/main/imagenet/main.py

# =========================
# Python helper (robust)
# =========================

echo "Reorganizing using Python..."

python3 <<EOF
import os
import shutil

val_dir = "val"
gt_file = "ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt"

# Official synset mapping (fixed order)
synset_file = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"

# Actually we need wnid mapping:
import urllib.request

url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
urllib.request.urlretrieve(url, "classes.txt")

# Proper mapping (WordNet IDs)
url2 = "https://raw.githubusercontent.com/formigone/tf-imagenet/master/synset.txt"
urllib.request.urlretrieve(url2, "synsets.txt")

with open("synsets.txt") as f:
    synsets = [line.strip() for line in f.readlines()]

with open(gt_file) as f:
    labels = [int(x.strip()) for x in f.readlines()]

images = sorted(os.listdir(val_dir))

for img, label in zip(images, labels):
    synset = synsets[label - 1]
    class_dir = os.path.join(val_dir, synset)
    os.makedirs(class_dir, exist_ok=True)
    shutil.move(os.path.join(val_dir, img), os.path.join(class_dir, img))

print("Done organizing validation set.")
EOF

# =========================
# STEP 4: Cleanup
# =========================
echo "Cleaning up..."

rm -rf ILSVRC2012_img_val.tar
rm -rf ILSVRC2012_img_val
rm -rf ILSVRC2012_devkit_t12.tar.gz
rm -rf ILSVRC2012_devkit_t12
rm -f *.txt

echo "All done. Final structure is in ./val/"
