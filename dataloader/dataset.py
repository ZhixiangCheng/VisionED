import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from dataloader.data_utils import check_num_view


class FinetuneEDDataset(Dataset):
    def __init__(self, acceptor_or_emitter_path_list, donor_or_solvent_path_list, labels, indexs, transforms, n_view=16, ret_index=False, args=None):
        check_num_view(acceptor_or_emitter_path_list, n_view)
        check_num_view(donor_or_solvent_path_list, n_view)

        self.args = args
        self.acceptor_or_emitter_path_list = np.concatenate(acceptor_or_emitter_path_list)
        self.donor_or_solvent_path_list = np.concatenate(donor_or_solvent_path_list)
        self.labels = np.repeat(labels, n_view, axis=0)
        self.indexs = np.repeat(indexs, n_view, axis=0)
        assert len(self.acceptor_or_emitter_path_list) == len(self.labels) == len(self.indexs)

        self.total_video = len(acceptor_or_emitter_path_list)
        self.total_n_view = len(acceptor_or_emitter_path_list) * n_view
        self.transforms = transforms
        self.n_view = n_view
        self.ret_index = ret_index

    def get_n_view(self, index):
        filename1 = self.acceptor_or_emitter_path_list[index]
        filename2 = self.donor_or_solvent_path_list[index]

        img1 = Image.open(filename1).convert('RGB')
        img2 = Image.open(filename2).convert('RGB')
        return img1, img2

    def __getitem__(self, index):
        n_view1, n_view2 = self.get_n_view(index)

        if self.transforms is not None:
            n_view1 = self.transforms(n_view1)
            n_view2 = self.transforms(n_view2)

        if self.ret_index:
            return n_view1, n_view2, self.labels[index], self.indexs[index]
        else:
            return n_view1, n_view2, self.labels[index]

    def __len__(self):
        return self.total_n_view


class PretrainEDDataset(Dataset):
    def __init__(self, path_list, indexs, chemical_labels, cluster_labels, max_type,
                 min_type, max_min_value, transforms, n_view=16, ret_index=False, args=None):
        check_num_view(path_list, n_view)

        self.args = args
        self.path_list = np.concatenate(path_list)
        self.chemical_labels = np.repeat(chemical_labels, n_view, axis=0)
        self.cluster_labels = np.repeat(cluster_labels, n_view, axis=0)
        self.max_type = np.repeat(max_type, n_view, axis=0)
        self.min_type = np.repeat(min_type, n_view, axis=0)
        self.max_min_value = np.repeat(max_min_value, n_view, axis=0)

        self.indexs = np.repeat(indexs, n_view, axis=0)
        assert len(self.path_list) == len(self.chemical_labels) == len(self.indexs)

        self.total_video = len(path_list)
        self.total_n_view = len(path_list) * n_view
        self.transforms = transforms
        self.n_view = n_view
        self.ret_index = ret_index

    def get_n_view(self, index):
        filename = self.path_list[index]
        img = Image.open(filename).convert('RGB')
        return img

    def __getitem__(self, index):
        n_view = self.get_n_view(index)

        if self.transforms is not None:
            n_view = self.transforms(n_view)

        if self.ret_index:
            return n_view, self.indexs[index], self.chemical_labels[index], self.cluster_labels[index], self.max_type[index], self.min_type[index], self.max_min_value[index]

        else:
            return n_view, self.chemical_labels[index], self.cluster_labels[index], self.max_type[index], self.min_type[index], self.max_min_value[index]

    def __len__(self):
        return self.total_n_view

