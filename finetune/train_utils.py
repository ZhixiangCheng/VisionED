import sys
import os
import torch
import numpy as np
from sklearn import metrics
from tqdm import tqdm
from utils.evaluate import metric as utils_evaluate_metric
from utils.evaluate import metric_multitask as utils_evaluate_metric_multitask
from utils.evaluate import metric_reg as utils_evaluate_metric_reg
from utils.evaluate import metric_reg_multitask as utils_evaluate_metric_reg_multitask
from model.base.predictor import RegMeanStdWrapper

import torch
import torch.distributed as dist
from tqdm import tqdm

from torch.distributed.nn import all_gather


def metric(y_true, y_pred, y_prob):
    auc = metrics.roc_auc_score(y_true, y_prob)
    return {
        "ROCAUC": auc,
    }


# save checkpoint
def save_finetune_ckpt(model, optimizer, loss, epoch, save_path, filename_pre, lr_scheduler=None, result_dict=None, logger=None):
    log = logger.info if logger is not None else print
    model_cpu = {k: v.cpu() for k, v in model.state_dict().items()}
    lr_scheduler = None if lr_scheduler is None else lr_scheduler.state_dict()
    state = {
            'epoch': epoch,
            'model_state_dict': model_cpu,
            'optimizer_state_dict': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler,
            'loss': loss,
            'result_dict': result_dict
        }
    if not os.path.exists(save_path):
        os.mkdir(save_path)
        log("Directory {} is created.".format(save_path))

    filename = '{}/{}.pth'.format(save_path, filename_pre)
    torch.save(state, filename)
    log('model has been saved as {}'.format(filename))


def train_one_epoch(model, optimizer, data_loader, criterion, device, epoch, task_type, tqdm_desc=""):
    assert task_type in ["classification", "regression"]
    if isinstance(model, RegMeanStdWrapper):
        model.set_train()

    model.train()
    accu_loss = torch.zeros(1).to(device)  # 累计损失
    optimizer.zero_grad()

    sample_num = 0
    data_loader = tqdm(data_loader, desc=tqdm_desc)
    for step, data in enumerate(data_loader):
        if len(data) == 2:
            images, labels = data
        elif len(data) == 3:
            images, labels, _ = data
        else:
            raise Exception("error in len(data)={}".format(len(data)))

        images, labels = images.to(device), labels.to(device)
        if isinstance(model, RegMeanStdWrapper):
            labels = (labels - model.targets_mean) / model.targets_std

        sample_num += images.shape[0]

        pred = model(images)
        labels = labels.view(pred.shape).to(torch.float64)

        loss = criterion(pred.double(), labels)

        if not torch.isfinite(loss):
            print('WARNING: finite loss, ending training ', loss)
            sys.exit(1)

        loss.backward()
        accu_loss += loss.detach()

        data_loader.desc = "[train epoch {}] loss: {:.3f}".format(epoch, accu_loss.item() / (step + 1))

        optimizer.step()
        optimizer.zero_grad()

    return accu_loss.item() / (step + 1)


@torch.no_grad()
def evaluate_on_video(model, data_loader, criterion, device, n_frame, task_type="classification",
                      inverse_scale_mean_std=None, return_data_dict=False, tqdm_desc=""):

    assert task_type in ["classification", "regression"]
    if isinstance(model, RegMeanStdWrapper):
        model.set_eval()

    model.eval()

    accu_loss = torch.zeros(1).to(device)

    y_scores, y_true, y_pred, y_prob, frame_indexs = [], [], [], [], []
    sample_num = 0
    data_loader = tqdm(data_loader, desc=tqdm_desc)
    for step, data in enumerate(data_loader):
        assert len(data) == 3
        images, labels, indexs = data
        if inverse_scale_mean_std is not None:
            mean, std = inverse_scale_mean_std
            labels = labels * std + mean
        images, labels, indexs = images.to(device), labels.to(device), indexs.to(device)
        sample_num += images.shape[0]

        with torch.no_grad():
            pred = model(images)
            labels = labels.view(pred.shape).to(torch.float64)
            loss = criterion(pred.double(), labels)
            accu_loss += loss.detach()
            data_loader.desc = "{}; loss: {:.3f}".format(tqdm_desc, accu_loss.item() / (step + 1))

        # pred = torch.cat(all_gather(pred), dim=0)
        # labels = torch.cat(all_gather(labels), dim=0)
        # indexs = torch.cat(all_gather(indexs), dim=0)

        y_true.append(labels.view(pred.shape))
        y_scores.append(pred)
        frame_indexs.append(indexs)

    y_true = torch.cat(y_true, dim=0).cpu().numpy()
    y_scores = torch.cat(y_scores, dim=0).cpu().numpy()
    frame_indexs = torch.cat(frame_indexs, dim=0).cpu().numpy()

    # print("y_true", y_true.shape)
    # print("y_scores", y_scores.shape)
    # print("frame_indexs", frame_indexs.shape)

    n_samples, n_tasks = len(frame_indexs), y_true.shape[1]
    argsort_frame_indexs = np.argsort(frame_indexs)

    assert np.unique(y_true[argsort_frame_indexs].reshape(-1, n_frame, n_tasks), axis=1).shape[1] == 1
    y_video_true, y_video_scores = y_true[argsort_frame_indexs].reshape(-1, n_frame, n_tasks)[:, 0], y_scores[
        argsort_frame_indexs].reshape(-1, n_frame, n_tasks).mean(axis=1)

    if y_true.shape[1] == 1:
        if task_type == "classification":
            y_video_pro = torch.sigmoid(torch.Tensor(y_video_scores))
            y_video_pred = torch.where(y_video_pro > 0.5, torch.Tensor([1]), torch.Tensor([0])).numpy()

            video_level_results = utils_evaluate_metric(y_video_true, y_video_pred, y_video_pro, empty=-1)
            results = video_level_results
            if return_data_dict:
                data_dict = {"video_level_results": video_level_results}
                return accu_loss.item() / (step + 1), results, data_dict
            else:
                return accu_loss.item() / (step + 1), results

        elif task_type == "regression":
            video_level_results = utils_evaluate_metric_reg(y_video_true, y_video_scores)
            if return_data_dict:
                data_dict = {"video_level_results": video_level_results}
                return accu_loss.item() / (step + 1), video_level_results, data_dict
            else:
                return accu_loss.item() / (step + 1), video_level_results

    elif y_true.shape[1] > 1:  # multi-task
        if task_type == "classification":
            y_video_pro = torch.sigmoid(torch.Tensor(y_video_scores))
            y_video_pred = torch.where(y_video_pro > 0.5, torch.Tensor([1]), torch.Tensor([0])).numpy()

            video_level_results = utils_evaluate_metric_multitask(y_video_true, y_video_pred, y_video_pro, num_tasks=y_true.shape[1], empty=-1)
            if return_data_dict:
                data_dict = {"video_level_results": video_level_results}
                return accu_loss.item() / (step + 1), video_level_results, data_dict
            else:
                return accu_loss.item() / (step + 1), video_level_results

        elif task_type == "regression":
            video_level_results = utils_evaluate_metric_reg_multitask(y_video_true, y_video_scores, num_tasks=y_video_true.shape[1])
            if return_data_dict:
                data_dict = {"video_level_results": video_level_results}
                return accu_loss.item() / (step + 1), video_level_results, data_dict
            else:
                return accu_loss.item() / (step + 1), video_level_results
    else:
        raise Exception("error in the number of task.")


def get_video_filename(video_path_list):
    video_filename_list = []
    for video_paths in video_path_list:
        if isinstance(video_paths, str):
            video_path = video_paths
            video_dir, filename = os.path.split(video_path)
            _, video_index = os.path.split(video_dir)
            video_filename_list.append("{}/{}".format(video_index, filename))
        else:
            video_filenames = []
            for video_path in video_paths:
                video_dir, filename = os.path.split(video_path)
                _, video_index = os.path.split(video_dir)
                video_filenames.append("{}/{}".format(video_index, filename))
            video_filename_list.append(video_filenames)
    return video_filename_list



