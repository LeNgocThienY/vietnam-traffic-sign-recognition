# Train / test split

`train_files.txt` (2,552 images) and `test_files.txt` (639 images) are the split lists that come with the original VNST dataset.

Notebook `00_dataset_exploration.ipynb` removes 684 near-duplicate images with perceptual hashing, which leaves 2,532 images. Some of the removed images are still listed in these files. Notebook `04_task4_roi.ipynb` handles this automatically: it keeps only images that still exist after cleaning and reports how many were skipped.

Split actually used for training and validation: **2,015 train images and 517 validation images** (images listed in `test_files.txt` are used for validation).
