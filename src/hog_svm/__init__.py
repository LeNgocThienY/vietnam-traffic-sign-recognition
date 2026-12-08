"""Classical pipeline: preprocessing, region proposals, shape checks, HOG features and a two-stage SVM.

Stages in order (one module each, tuned in notebooks 01-06):
    preprocessing -> segmentation / candidates / shapes -> roi -> features -> classifier
pipeline.py runs them end to end.
"""
