import os
import sys

sys.path.append("/home/ubuntu/VisionED")
from argparse import ArgumentParser
import numpy as np
import sys
import pandas as pd
import torch
from pathlib import Path
import torch.nn as nn
import torch.nn.functional as F
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.optim import SGD
from torch.utils.data import DataLoader
from loss.losses import FocalLoss
from dataloader.data_utils import simple_transforms_for_train, aug2_transforms_for_train, transforms_for_eval, simple_transforms_no_aug
from dataloader.dataset import PretrainEDDataset
from model.view.view_model import ChemicalClassifier, ClusterClassifier, MaxTypeClassifier, MinTypeClassifier, \
    MaxMinValueClassifier
from finetune.train_utils import save_finetune_ckpt
from model.model_utils import load_pretrained_component
from model.base.predictor import EDPredictor
from utils.logger import Logger
from utils.public_utils import fix_train_random_seed, setup_device, cal_torch_model_params, get_tqdm_desc, \
    is_left_better_right
from utils.splitter import *
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from utils.logger import Logger
from utils.evaluate import metric_reg_multitask as utils_evaluate_metric_reg_multitask
from sklearn.metrics import accuracy_score
from torch.distributed.nn import all_gather


def setup_DDP_mp(init_method, local_rank, rank, world_size, backend="nccl", verbose=False):
    if sys.platform == "win32":
        backend = "gloo"
    # If the OS is Windows or macOS, use gloo instead of nccl
    dist.init_process_group(backend=backend, init_method=init_method, world_size=world_size, rank=rank)
    # set distributed device
    device = torch.device("cuda:{}".format(local_rank))
    if verbose:
        print("Using device: {}".format(device))
        print(f"local rank: {local_rank}, global rank: {rank}, world size: {world_size}")
    return device


def parse_args():
    # Parse arguments
    parser = ArgumentParser(description='PyTorch Implementation of VisionED for Pre-training')

    # basic
    parser.add_argument('--dataroot', type=str, default="~/dataset/pretain", help='data root')
    parser.add_argument('--dataset', type=str, default="pretrain", help='dataset name')
    parser.add_argument('--gpu', type=str, default="0", help='GPUs of CUDA_VISIBLE_DEVICES, e.g. 0,1,2,3')
    parser.add_argument('--ngpu', type=int, default=8, help='number of GPUs to use')
    parser.add_argument('--workers', default=2, type=int, help='number of data loading workers (default: 8)')

    # ddp
    parser.add_argument("--nodes", default=1, type=int, help="number of nodes for distributed training")
    parser.add_argument("--ngpus_per_node", default=2, type=int,
                        help="number of GPUs per node for distributed training")
    parser.add_argument("--dist-url", default="tcp://127.0.0.1:12355", type=str,
                        help="url used to set up distributed training")
    parser.add_argument("--node_rank", default=0, type=int, help="node rank for distributed training")

    # optimizer
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum (default: 0.9)')
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")

    # train
    parser.add_argument('--seed', type=int, default=42, help='random seed (default: 42) to split dataset')
    parser.add_argument('--runseed', type=int, default=2025, help='random seed to run model (default: 2022)')
    parser.add_argument("--epochs", type=int, default=25, help="Number of epochs")
    parser.add_argument('--start_epoch', default=0, type=int,
                        help='manual epoch number (useful on restarts) (default: 0)')
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument('--num', default=2000000, type=int, help='dataset size (default: 2000000)')
    parser.add_argument("--resume", type=str, default=None,
                        help='Resume training from a path of checkpoint')
    parser.add_argument('--arch', default="none", type=str, choices=['arch1', 'arch2', 'arch3'],
                        help='prediction classifier (fine-tuning stage)')
    parser.add_argument('--imageSize', type=int, default=224, help='the height / width of the input image to network')
    parser.add_argument('--model_name', type=str, default="vit_small_patch16_224", help='model name')
    parser.add_argument('--n_view', type=int, default=6, help='the number of view')
    parser.add_argument('--close_image_aug', action='store_true', default=False,
                        help='whether to close data augmentation')
    parser.add_argument('--image_aug_name', type=str, default="simple", choices=["simple", "aug2"],
                        help='whether to close data augmentation')
    parser.add_argument('--task_type', type=str, default="regression", choices=["classification", "regression"],
                        help='task type')
    parser.add_argument('--save_finetune_ckpt', type=int, default=1, choices=[0, 1],
                        help='1 represents saving best ckpt, 0 represents no saving best ckpt')

    # log
    parser.add_argument('--log_dir', default='./logs/', help='path to log')

    # Parse arguments
    return parser.parse_args()


def print_only_rank0(text, logger=None):
    log = print if logger is None else logger.info
    if dist.get_rank() == 0:
        log(text)


def is_rank0():
    return dist.get_rank() == 0


def get_data(data, index, column):
    return data.iloc[index][column].values.tolist()


def load_views_data_list(args, dataroot, filenames):
    data = pd.read_csv(f'./dataset/pretrain/{args.dataset}.csv')

    train_index, temp_index = train_test_split(list(range(args.num)), test_size=0.2, shuffle=True, random_state=2025)

    val_index, test_index = train_test_split(temp_index, test_size=0.5, shuffle=True, random_state=2025)

    chemical_label_columns, cluster_label_column = data.columns[1:77], data.columns[77]
    max_type_column, min_type_column, max_min_value_column = data.columns[78], data.columns[79], data.columns[80:]

    train_chemical_labels = get_data(data, train_index, chemical_label_columns)
    valid_chemical_labels = get_data(data, val_index, chemical_label_columns)
    test_chemical_labels = get_data(data, test_index, chemical_label_columns)

    train_cluster_label = get_data(data, train_index, cluster_label_column)
    valid_cluster_label = get_data(data, val_index, cluster_label_column)
    test_cluster_label = get_data(data, test_index, cluster_label_column)

    train_max_type = get_data(data, train_index, max_type_column)
    valid_max_type = get_data(data, val_index, max_type_column)
    test_max_type = get_data(data, test_index, max_type_column)

    train_min_type = get_data(data, train_index, min_type_column)
    valid_min_type = get_data(data, val_index, min_type_column)
    test_min_type = get_data(data, test_index, min_type_column)

    train_max_min_value = get_data(data, train_index, max_min_value_column)
    valid_max_min_value = get_data(data, val_index, max_min_value_column)
    test_max_min_value = get_data(data, test_index, max_min_value_column)

    train_cid = data.iloc[train_index]["key"].tolist()
    val_cid = data.iloc[val_index]["key"].tolist()
    test_cid = data.iloc[test_index]["key"].tolist()

    train_path_list = [[f"{dataroot}/{cid}/density/{filename}" for filename in filenames] for cid in train_cid]
    valid_path_list = [[f"{dataroot}/{cid}/density/{filename}" for filename in filenames] for cid in val_cid]
    test_path_list = [[f"{dataroot}/{cid}/density/{filename}" for filename in filenames] for cid in test_cid]

    return train_index, train_path_list, train_chemical_labels, train_cluster_label, train_max_type, train_min_type, train_max_min_value, \
        val_index, valid_path_list, valid_chemical_labels, valid_cluster_label, valid_max_type, valid_min_type, valid_max_min_value, \
        test_index, test_path_list, test_chemical_labels, test_cluster_label, test_max_type, test_min_type, test_max_min_value


def train_one_epoch(model, optimizer, data_loader, chemicalClassifier, clusterClassifier, maxTypeClassifier,
                    minTypeClassifier, maxMinValueClassifier, criterionL1, criterionCE, criterionFocal1,
                    criterionFocal2, device, epoch, task_type, tqdm_desc=""):
    assert task_type in ["classification", "regression"]

    model.train()
    chemicalClassifier.train()
    clusterClassifier.train()
    maxTypeClassifier.train()
    minTypeClassifier.train()
    maxMinValueClassifier.train()

    accu_loss = torch.zeros(1).to(device)  # 累计损失
    accu_chemical_loss = torch.zeros(1).to(device)
    accu_cluster_loss = torch.zeros(1).to(device)
    accu_max_type_loss = torch.zeros(1).to(device)
    accu_min_type_loss = torch.zeros(1).to(device)
    accu_max_min_value_loss = torch.zeros(1).to(device)
    optimizer.zero_grad()

    sample_num = 0
    data_loader = tqdm(data_loader, desc=tqdm_desc)
    for step, data in enumerate(data_loader):
        if len(data) == 6:
            images, chemical_labels, cluster_labels, max_type, min_type, max_min_value = data
        elif len(data) == 7:
            images, _, chemical_labels, cluster_labels, max_type, min_type, max_min_value = data
        else:
            raise Exception("error in len(data)={}".format(len(data)))

        images, chemical_labels, cluster_labels, max_type, min_type, max_min_value = images.to(
            device), chemical_labels.to(device), cluster_labels.to(device), max_type.to(
            device), min_type.to(device), max_min_value.to(device)

        sample_num += images.shape[0]

        pred_feature = model(images)

        chemical_pred = chemicalClassifier(pred_feature)
        cluster_pred = clusterClassifier(pred_feature)
        max_type_pred = maxTypeClassifier(pred_feature)
        min_type_pred = minTypeClassifier(pred_feature)
        max_min_value_pred = maxMinValueClassifier(pred_feature)

        chemical_labels = chemical_labels.view(chemical_pred.shape).to(torch.float64)
        # cluster_labels = cluster_labels.view(cluster_pred.shape).to(torch.float64)
        # max_type = max_type.view(max_type_pred.shape).to(torch.float64)
        # min_type = min_type.view(min_type_pred.shape).to(torch.float64)
        max_min_value = max_min_value.view(max_min_value_pred.shape).to(torch.float64)
        
        # EGP
        chemical_loss = criterionL1(chemical_pred.double(), chemical_labels)
        # QCP
        cluster_loss = criterionCE(cluster_pred.double(), cluster_labels)
        # CAP
        max_type_loss = criterionFocal1(max_type_pred.double(), max_type)
        min_type_loss = criterionFocal2(min_type_pred.double(), min_type)
        max_min_value_loss = criterionL1(max_min_value_pred.double(), max_min_value)

        loss = chemical_loss + cluster_loss + max_type_loss + min_type_loss + max_min_value_loss

        if not torch.isfinite(loss):
            print('WARNING: finite loss, ending training ', loss)
            sys.exit(1)

        loss.backward()
        accu_loss += loss.detach()
        accu_chemical_loss += chemical_loss.detach()
        accu_cluster_loss += cluster_loss.detach()
        accu_max_type_loss += max_type_loss.detach()
        accu_min_type_loss += min_type_loss.detach()
        accu_max_min_value_loss += max_min_value_loss.detach()

        data_loader.desc = "[train epoch {}] total loss: {:.4f}; " \
                           "chemical loss: {:.4f}; cluster loss: {:.8f}; max_type loss: {:.8f}; " \
                           "min_type loss: {:.8f}, max_min_value loss: {:.8f}]". \
            format(epoch, accu_loss.item() / (step + 1), accu_chemical_loss.item() / (step + 1),
                   accu_max_type_loss.item() / (step + 1), accu_max_type_loss.item() / (step + 1),
                   accu_min_type_loss.item() / (step + 1), accu_max_min_value_loss.item() / (step + 1))

        optimizer.step()
        optimizer.zero_grad()

    return accu_loss.item() / (step + 1)


@torch.no_grad()
def evaluate_on(model, data_loader, chemicalClassifier, clusterClassifier, maxTypeClassifier,
                      minTypeClassifier, maxMinValueClassifier, criterionL1, criterionCE, criterionFocal1,
                      criterionFocal2, device, return_data_dict, n_view, task_type, tqdm_desc=""):
    model.eval()
    chemicalClassifier.eval()
    clusterClassifier.eval()
    maxTypeClassifier.eval()
    minTypeClassifier.eval()
    maxMinValueClassifier.eval()

    accu_loss = torch.zeros(1).to(device)
    accu_chemical_loss = torch.zeros(1).to(device)
    accu_cluster_loss = torch.zeros(1).to(device)
    accu_max_type_loss = torch.zeros(1).to(device)
    accu_min_type_loss = torch.zeros(1).to(device)
    accu_max_min_value_loss = torch.zeros(1).to(device)

    chemical_y_scores, chemical_y_true, chemical_y_pred, view_indexs = [], [], [], []
    cluster_y_scores, cluster_y_true, cluster_y_pred = [], [], []
    max_y_scores, max_y_true, max_y_pred = [], [], []
    min_y_scores, min_y_true, min_y_pred = [], [], []
    max_min_y_scores, max_min_y_true, max_min_y_pred = [], [], []

    data_loader = tqdm(data_loader, desc=tqdm_desc)
    for step, data in enumerate(data_loader):
        images, indexs, chemical_labels, cluster_labels, max_type, min_type, max_min_value = data

        images, indexs, chemical_labels, cluster_labels, max_type, min_type, max_min_value = images.to(
            device), indexs.to(device), chemical_labels.to(device), cluster_labels.to(device), max_type.to(
            device), min_type.to(device), max_min_value.to(device)

        with torch.no_grad():
            pred_feature = model(images)

            chemical_pred = chemicalClassifier(pred_feature)
            cluster_pred = clusterClassifier(pred_feature)
            max_type_pred = maxTypeClassifier(pred_feature)
            min_type_pred = minTypeClassifier(pred_feature)
            max_min_value_pred = maxMinValueClassifier(pred_feature)

            chemical_labels = chemical_labels.view(chemical_pred.shape).to(torch.float64)
            # cluster_labels = cluster_labels.view(cluster_pred.shape).to(torch.float64)
            # max_type = max_type.view(max_type_pred.shape).to(torch.float64)
            # min_type = min_type.view(min_type_pred.shape).to(torch.float64)
            max_min_value = max_min_value.view(max_min_value_pred.shape).to(torch.float64)

            chemical_loss = criterionL1(chemical_pred.double(), chemical_labels)
            cluster_loss = criterionCE(cluster_pred.double(), cluster_labels)
            max_type_loss = criterionFocal1(max_type_pred.double(), max_type)
            min_type_loss = criterionFocal2(min_type_pred.double(), min_type)
            max_min_value_loss = criterionL1(max_min_value_pred.double(), max_min_value)

            loss = chemical_loss + cluster_loss + max_type_loss + min_type_loss + max_min_value_loss

        accu_loss += loss.detach()
        accu_chemical_loss += chemical_loss.detach()
        accu_cluster_loss += cluster_loss.detach()
        accu_max_type_loss += max_type_loss.detach()
        accu_min_type_loss += min_type_loss.detach()
        accu_max_min_value_loss += max_min_value_loss.detach()

        data_loader.desc = "[total loss: {:.4f}; " \
                           "chemical loss: {:.4f}; cluster loss: {:.8f}; max_type loss: {:.8f}; " \
                           "min_type loss: {:.8f}, max_min_value loss: {:.8f}]". \
            format(accu_loss.item() / (step + 1), accu_chemical_loss.item() / (step + 1),
                   accu_max_type_loss.item() / (step + 1), accu_max_type_loss.item() / (step + 1),
                   accu_min_type_loss.item() / (step + 1), accu_max_min_value_loss.item() / (step + 1))

        indexs = torch.cat(all_gather(indexs), dim=0)
        view_indexs.append(indexs)

        chemical_pred = torch.cat(all_gather(chemical_pred), dim=0)
        chemical_labels = torch.cat(all_gather(chemical_labels), dim=0)
        chemical_y_true.append(chemical_labels.view(chemical_pred.shape))
        chemical_y_scores.append(chemical_pred)

        cluster_pred = torch.cat(all_gather(cluster_pred), dim=0)
        cluster_labels = torch.cat(all_gather(cluster_labels), dim=0)
        cluster_y_true.append(cluster_labels)
        cluster_y_scores.append(cluster_pred)

        max_type_pred = torch.cat(all_gather(max_type_pred), dim=0)
        max_type = torch.cat(all_gather(max_type), dim=0)
        max_y_true.append(max_type)
        max_y_scores.append(max_type_pred)

        min_type_pred = torch.cat(all_gather(min_type_pred), dim=0)
        min_type = torch.cat(all_gather(min_type), dim=0)
        min_y_true.append(min_type)
        min_y_scores.append(min_type_pred)

        max_min_value_pred = torch.cat(all_gather(max_min_value_pred), dim=0)
        max_min_value = torch.cat(all_gather(max_min_value), dim=0)
        max_min_y_true.append(max_min_value.view(max_min_value_pred.shape))
        max_min_y_scores.append(max_min_value_pred)

    chemical_y_true = torch.cat(chemical_y_true, dim=0).cpu().numpy()
    chemical_y_scores = torch.cat(chemical_y_scores, dim=0).cpu().numpy()

    cluster_y_true = torch.cat(cluster_y_true, dim=0).cpu().numpy()
    cluster_y_scores = torch.cat(cluster_y_scores, dim=0).cpu().numpy()

    max_y_true = torch.cat(max_y_true, dim=0).cpu().numpy()
    max_y_scores = torch.cat(max_y_scores, dim=0).cpu().numpy()

    min_y_true = torch.cat(min_y_true, dim=0).cpu().numpy()
    min_y_scores = torch.cat(min_y_scores, dim=0).cpu().numpy()

    max_min_y_true = torch.cat(max_min_y_true, dim=0).cpu().numpy()
    max_min_y_scores = torch.cat(max_min_y_scores, dim=0).cpu().numpy()

    view_indexs = torch.cat(view_indexs, dim=0).cpu().numpy()
    n_samples, chemical_n_tasks, cluster_n_tasks = len(view_indexs), chemical_y_true.shape[1], 100
    max_n_tasks, min_n_tasks, max_min_n_tasks = 18, 17, max_min_y_true.shape[1]
    argsort_view_indexs = np.argsort(view_indexs)

    assert np.unique(chemical_y_true[argsort_view_indexs].reshape(-1, n_view, chemical_n_tasks), axis=1).shape[1] == 1

    chemical_y_true, chemical_y_scores = chemical_y_true[argsort_view_indexs].reshape(-1, n_view, chemical_n_tasks)[:, 0], \
        chemical_y_scores[argsort_view_indexs].reshape(-1, n_view, chemical_n_tasks).mean(axis=1)

    cluster_y_true, cluster_y_scores = cluster_y_true[argsort_view_indexs].reshape(-1, n_view, 1)[:,0], \
        cluster_y_scores[argsort_view_indexs].reshape(-1, n_view, cluster_n_tasks).mean(axis=1)

    max_y_true, max_y_scores = max_y_true[argsort_view_indexs].reshape(-1, n_view, 1)[:, 0], \
        max_y_scores[argsort_view_indexs].reshape(-1, n_view, max_n_tasks).mean(axis=1)

    min_y_true, min_y_scores = min_y_true[argsort_view_indexs].reshape(-1, n_view, 1)[:, 0], \
        min_y_scores[argsort_view_indexs].reshape(-1, n_view, min_n_tasks).mean(axis=1)

    max_min_y_true, max_min_y_scores = max_min_y_true[argsort_view_indexs].reshape(-1, n_view, max_min_n_tasks)[:, 0], \
        max_min_y_scores[argsort_view_indexs].reshape(-1, n_view, max_min_n_tasks).mean(axis=1)

    chemical_results = utils_evaluate_metric_reg_multitask(chemical_y_true, chemical_y_scores, num_tasks=chemical_y_true.shape[1])
    max_min_results = utils_evaluate_metric_reg_multitask(max_min_y_true, max_min_y_scores, num_tasks=max_min_y_true.shape[1])
    # print("chemical_y_true: ", chemical_y_true.shape)
    # print("chemical_y_scores: ", chemical_y_scores.shape)

    cluster_y_pro = F.softmax(torch.Tensor(cluster_y_scores), dim=1)
    cluster_y_pred = torch.argmax(cluster_y_pro, dim=1).numpy()
    # print("cluster_y_scores: ", cluster_y_scores.shape)
    # print("cluster_y_true: ", cluster_y_true.shape)
    # print("cluster_y_pred: ", cluster_y_pred.shape)
    # print("cluster_y_pro: ", cluster_y_pro.shape)
    cluster_results = accuracy_score(cluster_y_true, cluster_y_pred)

    max_y_pro = F.softmax(torch.Tensor(max_y_scores), dim=1)
    max_y_pred = torch.argmax(max_y_pro, dim=1).numpy()
    max_results = accuracy_score(max_y_true, max_y_pred)

    min_y_pro = F.softmax(torch.Tensor(min_y_scores), dim=1)
    min_y_pred = torch.argmax(min_y_pro, dim=1).numpy()
    min_results = accuracy_score(min_y_true, min_y_pred)

    if return_data_dict:
        data_dict = {
            "chemical_results": chemical_results,
            "cluster_results": cluster_results,
            "max_results": max_results,
            "min_results": min_results,
            "max_min_results": max_min_results
            }
        return accu_loss.item() / (step + 1), chemical_results, data_dict
    else:
        return accu_loss.item() / (step + 1), chemical_results


def main(local_rank, ngpus_per_node, args):
    args.local_rank = local_rank
    args.rank = args.node_rank * ngpus_per_node + local_rank

    device = setup_DDP_mp(init_method=args.dist_url, local_rank=args.local_rank, rank=args.rank,
                          world_size=args.world_size, verbose=True)

    ########################## basic
    # os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    args.log_dir = args.log_dir / Path(args.dataset) / Path(args.model_name) / Path("seed" + str(args.seed))
    args.tb_dir = os.path.join(args.log_dir, "tb")
    log_filename = "logs.log"
    log_path = args.log_dir / Path(log_filename)
    try:
        if not os.path.exists(args.log_dir):
            os.makedirs(args.log_dir)
    except:
        pass
    logMaster = Logger(str(log_path))
    logger = logMaster.get_logger('main')
    print_only_rank0("run command: " + " ".join(sys.argv), logger=logger)
    print_only_rank0("log_dir: {}".format(args.log_dir), logger=logger)

    # fix random seeds
    fix_train_random_seed(args.runseed)

    ######################### basic information of data
    eval_metric = "mae"
    min_value = np.inf
    valid_select = "min"
    criterionL1 = nn.SmoothL1Loss()
    criterionCE = nn.CrossEntropyLoss()
    criterionFocal1 = FocalLoss(gamma=2, task_type='multi-class', num_classes=18)
    criterionFocal2 = FocalLoss(gamma=2, task_type='multi-class', num_classes=17)

    stat_mean, stat_std, inverse_scale_mean_std = None, None, None

    ########################## load dataset
    # Load dataset
    print_only_rank0("load dataset", logger=logger)
    if args.close_image_aug:
        train_transforms = simple_transforms_no_aug(mean_std=(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
        eval_transforms = simple_transforms_no_aug(mean_std=(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    else:
        train_transforms = simple_transforms_for_train(resize=args.imageSize,
                                                       mean_std=(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
        eval_transforms = transforms_for_eval(resize=(args.imageSize, args.imageSize),
                                              img_size=(args.imageSize, args.imageSize),
                                              mean_std=(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))

    filenames = ["x_0.png", "x_180.png", "x_-90.png", "x_90.png", "y_-90.png", "y_90.png"]

    train_index, train_path_list, train_chemical_labels, train_cluster_label, train_max_type, train_min_type, train_max_min_value, \
        val_index, valid_path_list, valid_chemical_labels, valid_cluster_label, valid_max_type, valid_min_type, valid_max_min_value, \
        test_index, test_path_list, test_chemical_labels, test_cluster_label, test_max_type, test_min_type, test_max_min_value = load_views_data_list(
        args, args.dataroot, filenames)


    train_Dataset = PretrainEDDataset(train_path_list, indexs=train_index,
                                              chemical_labels=train_chemical_labels,
                                              cluster_labels=train_cluster_label,
                                              max_type=train_max_type,
                                              min_type=train_min_type,
                                              max_min_value=train_max_min_value,
                                              transforms=train_transforms, n_view=args.n_view, ret_index=True)
    valid_Dataset = PretrainEDDataset(valid_path_list, indexs=val_index,
                                              chemical_labels=valid_chemical_labels,
                                              cluster_labels=valid_cluster_label,
                                              max_type=valid_max_type,
                                              min_type=valid_min_type,
                                              max_min_value=valid_max_min_value,
                                              transforms=eval_transforms,
                                              n_view=args.n_view, ret_index=True)
    test_Dataset = PretrainEDDataset(test_path_list, indexs=test_index,
                                             chemical_labels=test_chemical_labels,
                                             cluster_labels=test_cluster_label,
                                             max_type=test_max_type,
                                             min_type=test_min_type,
                                             max_min_value=test_max_min_value,
                                             transforms=eval_transforms,
                                             n_view=args.n_view, ret_index=True)

    batch_size = args.batch // args.world_size
    train_sampler = DistributedSampler(train_Dataset, shuffle=True)
    valid_sampler = DistributedSampler(valid_Dataset, shuffle=False)
    test_sampler = DistributedSampler(test_Dataset, shuffle=False)
    train_dataloader = DataLoader(train_Dataset, batch_size=batch_size, sampler=train_sampler,
                                  num_workers=args.workers, pin_memory=True)
    valid_dataloader = DataLoader(valid_Dataset, batch_size=batch_size // 2, sampler=valid_sampler,
                                  num_workers=args.workers, pin_memory=True)
    test_dataloader = DataLoader(test_Dataset, batch_size=batch_size // 2, sampler=test_sampler,
                                 num_workers=args.workers, pin_memory=True)

    ########################## load model
    # Load model
    print_only_rank0("add mlp [{}] for descriptor task".format(args.arch))
    VisionED = EDPredictor(model_name=args.model_name, head_arch="none", num_tasks=None, pretrained=True)
    num_features = VisionED.in_features

    chemicalClassifier = ChemicalClassifier(in_features=num_features, num_tasks=76)
    clusterClassifier = ClusterClassifier(in_features=num_features, num_tasks=100)
    maxTypeClassifier = MaxTypeClassifier(in_features=num_features, num_tasks=18)
    minTypeClassifier = MinTypeClassifier(in_features=num_features, num_tasks=17)
    maxMinValueClassifier = MaxMinValueClassifier(in_features=num_features, num_tasks=2)

    # Resume weights
    if args.resume is not None and args.resume != "None":
        load_flag, resume_desc = load_pretrained_component(VisionED, args.resume, "VisionED", consistency=False)
        assert load_flag, "error in loading pretrained model {}.".format(args.resume)
        print("[resume description] {}".format(resume_desc))

    model_params_num = cal_torch_model_params(VisionED, unit="M")
    chemicalClassifier_params_num = cal_torch_model_params(chemicalClassifier, unit="M")
    clusterClassifier_params_num = cal_torch_model_params(clusterClassifier, unit="M")
    maxTypeClassifier_params_num = cal_torch_model_params(maxTypeClassifier, unit="M")
    minTypeClassifier_params_num = cal_torch_model_params(minTypeClassifier, unit="M")
    maxMinValueClassifier_params_num = cal_torch_model_params(maxMinValueClassifier, unit="M")

    print_only_rank0("VisionED: {}".format(model_params_num), logger=logger)
    print_only_rank0("chemicalClassifier: {}".format(chemicalClassifier_params_num), logger=logger)
    print_only_rank0("clusterClassifier_params_num: {}".format(clusterClassifier_params_num), logger=logger)
    print_only_rank0("maxTypeClassifier_params_num: {}".format(maxTypeClassifier_params_num), logger=logger)
    print_only_rank0("minTypeClassifier_params_num: {}".format(minTypeClassifier_params_num), logger=logger)
    print_only_rank0("maxMinValueClassifier_params_num: {}".format(maxMinValueClassifier_params_num), logger=logger)

    # Loss and optimizer
    optim_params = [{"params": VisionED.parameters()},
                    {"params": chemicalClassifier.parameters()},
                    {"params": clusterClassifier.parameters()},
                    {"params": maxTypeClassifier.parameters()},
                    {"params": minTypeClassifier.parameters()},
                    {"params": maxMinValueClassifier.parameters()}, ]

    optimizer = SGD(optim_params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    VisionED = DDP(VisionED.to(device), device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)

    chemicalClassifier = DDP(chemicalClassifier.to(device), device_ids=[local_rank], output_device=local_rank,
                             broadcast_buffers=False)
    clusterClassifier = DDP(clusterClassifier.to(device), device_ids=[local_rank], output_device=local_rank,
                            broadcast_buffers=False)
    maxTypeClassifier = DDP(maxTypeClassifier.to(device), device_ids=[local_rank], output_device=local_rank,
                            broadcast_buffers=False)
    minTypeClassifier = DDP(minTypeClassifier.to(device), device_ids=[local_rank], output_device=local_rank,
                            broadcast_buffers=False)
    maxMinValueClassifier = DDP(maxMinValueClassifier.to(device), device_ids=[local_rank], output_device=local_rank,
                                broadcast_buffers=False)

    ########################## train
    results = {'highest_valid': min_value,
               'final_train': min_value,
               'final_test': min_value,
               'highest_train': min_value}

    early_stop = 0
    patience = 30
    for epoch in range(args.start_epoch, args.epochs):
        # [*] set sampler
        train_dataloader.sampler.set_epoch(epoch)
        valid_dataloader.sampler.set_epoch(epoch)
        test_dataloader.sampler.set_epoch(epoch)

        tqdm_train_desc, tqdm_eval_train_desc, tqdm_eval_val_desc, tqdm_eval_test_desc = get_tqdm_desc(args.dataset,
                                                                                                       epoch)

        train_loss = train_one_epoch(model=VisionED, optimizer=optimizer, data_loader=train_dataloader,
                                     chemicalClassifier=chemicalClassifier, clusterClassifier=clusterClassifier,
                                     maxTypeClassifier=maxTypeClassifier,minTypeClassifier=minTypeClassifier,
                                     maxMinValueClassifier=maxMinValueClassifier, criterionL1=criterionL1,
                                     criterionCE=criterionCE, criterionFocal1=criterionFocal1,
                                     criterionFocal2=criterionFocal2, device=device, epoch=epoch,
                                     task_type=args.task_type, tqdm_desc=tqdm_train_desc)

        # print_only_rank0(str(train_loss), logger=logger)

        # evaluate
        # train_loss, train_results, train_data_dict = evaluate_on(model=VisionED, data_loader=train_dataloader,
        #                                                                criterion=criterion, device=device,
        #                                                                n_view=args.n_view, task_type=args.task_type,
        #                                                                return_data_dict=True,
        #                                                                inverse_scale_mean_std=inverse_scale_mean_std,
        #                                                                tqdm_desc=tqdm_eval_train_desc)
        train_loss, train_results, train_data_dict = train_loss, {eval_metric.upper(): "no evaluate"}, None
        val_loss, val_results, val_data_dict = evaluate_on(model=VisionED, data_loader=valid_dataloader,
                                                                 chemicalClassifier=chemicalClassifier,
                                                                 clusterClassifier=clusterClassifier,
                                                                 maxTypeClassifier=maxTypeClassifier,
                                                                 minTypeClassifier=minTypeClassifier,
                                                                 maxMinValueClassifier=maxMinValueClassifier,
                                                                 criterionL1=criterionL1,
                                                                 criterionCE=criterionCE,
                                                                 criterionFocal1=criterionFocal1,
                                                                 criterionFocal2=criterionFocal2,
                                                                 device=device,
                                                                 n_view=args.n_view, task_type=args.task_type,
                                                                 return_data_dict=True, tqdm_desc=tqdm_eval_val_desc)
        test_loss, test_results, test_data_dict = evaluate_on(model=VisionED, data_loader=test_dataloader,
                                                                    chemicalClassifier=chemicalClassifier,
                                                                    clusterClassifier=clusterClassifier,
                                                                    maxTypeClassifier=maxTypeClassifier,
                                                                    minTypeClassifier=minTypeClassifier,
                                                                    maxMinValueClassifier=maxMinValueClassifier,
                                                                    criterionL1=criterionL1,
                                                                    criterionCE=criterionCE,
                                                                    criterionFocal1=criterionFocal1,
                                                                    criterionFocal2=criterionFocal2,
                                                                    device=device,
                                                                    n_view=args.n_view, task_type=args.task_type,
                                                                    return_data_dict=True,
                                                                    tqdm_desc=tqdm_eval_test_desc)

        train_result = train_results[eval_metric.upper()]
        valid_result = val_results[eval_metric.upper()]
        test_result = test_results[eval_metric.upper()]

        print_only_rank0({"dataset": args.dataset, "epoch": epoch, "Loss": train_loss, 'Train': train_result,
                          'Validation': val_data_dict, 'Test': test_data_dict}, logger=logger)

        save_finetune_ckpt(VisionED, optimizer, round(train_loss, 4), epoch, args.log_dir, f"VisionED_{epoch}",
                           lr_scheduler=None, result_dict=results)

        if is_left_better_right(valid_result, results['highest_valid'], standard=valid_select):
            results['highest_valid'] = valid_result
            results['final_train'] = train_result
            results['final_test'] = test_result

            if args.save_finetune_ckpt == 1:
                save_finetune_ckpt(VisionED, optimizer, round(train_loss, 4), epoch, args.log_dir, "valid_best",
                                   lr_scheduler=None, result_dict=results)

            early_stop = 0
        else:
            early_stop += 1
            if early_stop > patience:
                break

    print_only_rank0("results: {}\n".format(results))


if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
    args = parse_args()
    args.world_size = args.ngpus_per_node * args.nodes
    mp.spawn(main, nprocs=args.ngpus_per_node, args=(args.ngpus_per_node, args))

