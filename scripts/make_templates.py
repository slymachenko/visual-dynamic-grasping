import argparse

from visugrasp.objects import OBJECTS
from visugrasp.vision.templates import build_all

if __name__ == "__main__":
    # data/images/<object>/*.bmp + bg.bmp -> data/templates/<object>.npy
    build_all(list(OBJECTS))
