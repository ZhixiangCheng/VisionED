import os.path
import random
from collections import defaultdict

import numpy as np
import pandas as pd
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms_factory import create_transform
from torch import nn
from torchvision import transforms
from tqdm import tqdm


class RandomApply(nn.Module):
    def __init__(self, fn, p):
        super().__init__()
        self.fn = fn
        self.p = p

    def forward(self, x):
        if random.random() > self.p:
            return x
        return self.fn(x)


def simple_transforms_for_train(resize=224, mean_std=None, p=0.3):
    if mean_std is None:
        mean, std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    else:
        mean, std = mean_std[0], mean_std[1]
    img_transforms = transforms.Compose([transforms.CenterCrop(resize), transforms.RandomGrayscale(p=p),
                                         RandomApply(transforms.ColorJitter(brightness=[0.6, 1.4], contrast=[0.6, 1.4], saturation=[0.6, 1.4]), p=p),
                                         RandomApply(transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)), p=p),
                                         transforms.ToTensor(),
                                         transforms.Normalize(mean=mean, std=std)])
    return img_transforms


def aug2_transforms_for_train(resize=224, mean_std=None, p=0.2, rotation=False):
    if mean_std is None:
        mean, std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    else:
        mean, std = mean_std[0], mean_std[1]
    img_transforms = transforms.Compose([transforms.CenterCrop(resize), transforms.RandomGrayscale(p),
                                         transforms.RandomRotation(degrees=360), transforms.RandomHorizontalFlip(),
                                         transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return img_transforms


def simple_transforms_no_aug(mean_std=None):
    if mean_std is None:
        mean, std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    else:
        mean, std = mean_std[0], mean_std[1]
    img_transforms = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return img_transforms


def transforms_for_train(config, is_training=True):
    return create_transform(**config, is_training=is_training)


def transforms_for_eval(resize=(224, 224), img_size=(224, 224), mean_std=None):
    if mean_std is None:
        mean, std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    else:
        mean, std = mean_std[0], mean_std[1]
    return transforms.Compose([
        transforms.Resize(resize),
        transforms.RandomCrop(img_size),
        # transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


def check_num_view(video_path_list, n_frame):
    for idx, frame_path_list in enumerate(video_path_list):
        assert len(frame_path_list) == n_frame, \
            "The view number of video {} is {}, not equal to the expected {}"\
                .format(idx, len(frame_path_list), n_frame)


