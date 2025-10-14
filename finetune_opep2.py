import os
import sys
from argparse import ArgumentParser
import numpy as np
import sys
import pandas as pd
import torch
import torch.nn as nn
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.optim import SGD
from torch.utils.data import DataLoader
from numpy import load
from dataloader.data_utils import simple_transforms_for_train, transforms_for_eval, simple_transforms_no_aug
from dataloader.dataset import FinetuneEDDataset
from model.base.predictor import EDPredictor, RegMeanStdWrapper
from model.model_utils import load_pretrained_component
from utils.public_utils import fix_train_random_seed, setup_device, cal_torch_model_params, get_tqdm_desc, \
    is_left_better_right, Logger
from model.view.view_model import FinetuneClassifier
from utils.evaluate import metric_reg as utils_evaluate_metric_reg
from tqdm import tqdm


def parse_args():
    # Parse arguments
    parser = ArgumentParser(description='PyTorch Implementation of VisionED for Fine-Tuning with Step Mode')

    # basic
    parser.add_argument('--dataset', type=str, default="OPEP2", help='dataset name')
    parser.add_argument('--label', type=str, default="Voc", help='dataset name')
    parser.add_argument('--dataroot', type=str, default="~/datasets/finetune/pce/OPEP2",  help='data root')
    parser.add_argument('--type', default='acceptor', type=str, help='acceptor or donor')
    parser.add_argument('--gpu', type=str, default="0", help='GPUs of CUDA_VISIBLE_DEVICES, e.g. 0,1,2,3')
    parser.add_argument('--ngpu', type=int, default=8, help='number of GPUs to use')
    parser.add_argument('--workers', default=8, type=int, help='number of data loading workers (default: 8)')

    # optimizer
    parser.add_argument("--warmup_rate", type=float, default=1e-3, help="warmup rate")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum (default: 0.9)')
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Weight decay")

    # train
    parser.add_argument('--seed', type=int, default=42, help='random seed (default: 42) to split dataset')
    parser.add_argument('--runseed', type=int, default=2025, help='random seed to run model (default: 2024)')
    parser.add_argument("--epochs", type=int, default=25, help="Number of epochs")
    parser.add_argument('--start_epoch', default=0, type=int,
                        help='manual epoch number (useful on restarts) (default: 0)')
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--resume", type=str, default="~/ckpts/pretrain/VisionED.pth",
                        help='Resume training from a path of checkpoint')
    parser.add_argument('--arch', default="arch1", type=str, choices=['arch1', 'arch2', 'arch3', 'arch4', 'arch5'],
                        help='prediction classifier (fine-tuning stage)')
    parser.add_argument('--imageSize', type=int, default=224, help='the height / width of the input image to network')
    parser.add_argument('--model_name', type=str, default="vit_small_patch16_224", help='model name')
    parser.add_argument('--n_view', type=int, default=60, help='the number of view')
    parser.add_argument('--close_image_aug', action='store_true', default=False,
                        help='whether to use data augmentation')
    parser.add_argument('--task_type', type=str, default="regression", choices=["classification", "regression"],
                        help='task type')
    parser.add_argument('--save_finetune_ckpt', type=int, default=1, choices=[0, 1],
                        help='1 represents saving best ckpt, 0 represents no saving best ckpt')
    parser.add_argument('--reg_mean_std', default="none", type=str, choices=['none', 'self'], help='')
    parser.add_argument("--eval_step", type=int, default=5, help="")
    parser.add_argument('--model_key', default="model_state_dict", type=str, help='')


    # params
    parser.add_argument("--dropout", type=float, default=0.5, help="")
    parser.add_argument("--activation_fn", type=str, default="gelu", help="",
                        choices=["relu", "gelu", "tanh", "softplus", "linear"])

    parser.add_argument('--log_dir', default='./logs/OPEP2', help='path to log')

    # Parse arguments
    return parser.parse_args()


@torch.no_grad()
def evaluate_on_video(model, finetuneClassifier, data_loader, criterion, device, n_view, task_type="classification",
                      inverse_scale_mean_std=None, return_data_dict=False, tqdm_desc=""):

    assert task_type in ["classification", "regression"]
    # if isinstance(model, RegMeanStdWrapper):
    #     model.set_eval()

    model.eval()
    finetuneClassifier.eval()

    accu_loss = torch.zeros(1).to(device)

    y_scores, y_true, y_pred, y_prob, frame_indexs = [], [], [], [], []
    sample_num = 0
    data_loader = tqdm(data_loader, desc=tqdm_desc)
    for step, data in enumerate(data_loader):
        a_images, d_images, labels, indexs = data
        if inverse_scale_mean_std is not None:
            mean, std = inverse_scale_mean_std
            # labels = labels * std + mean
        a_images, d_images, labels, indexs = a_images.to(device), d_images.to(device), labels.to(device), indexs.to(device)
        sample_num += a_images.shape[0]

        with torch.no_grad():
            feat1, feat2 = model(a_images), model(d_images)
            pair_feat = torch.cat([feat1, feat2], dim=1)

            pred = finetuneClassifier(pair_feat)

            labels = labels.view(pred.shape).to(torch.float64)
            loss = criterion(pred.double() * std + mean, labels)
            accu_loss += loss.detach()
            data_loader.desc = "{}; loss: {:.3f}".format(tqdm_desc, accu_loss.item() / (step + 1))

        y_true.append(labels.view(pred.shape))
        y_scores.append(pred)
        frame_indexs.append(indexs)

    y_true = torch.cat(y_true, dim=0).cpu().numpy()
    y_scores = torch.cat(y_scores, dim=0).cpu().numpy()
    frame_indexs = torch.cat(frame_indexs, dim=0).cpu().numpy()

    n_samples, n_tasks = len(frame_indexs), y_true.shape[1]
    argsort_view_indexs = np.argsort(frame_indexs)

    assert np.unique(y_true[argsort_view_indexs].reshape(-1, n_view, n_tasks), axis=1).shape[1] == 1
    y_true, y_scores = y_true[argsort_view_indexs].reshape(-1, n_view, n_tasks)[:, 0], y_scores[
        argsort_view_indexs].reshape(-1, n_view, n_tasks).mean(axis=1)

    level_results = utils_evaluate_metric_reg(y_true, y_scores * std + mean)
    if return_data_dict:
        data_dict = {"level_results": level_results}
        return accu_loss.item() / (step + 1), level_results, data_dict
    else:
        return accu_loss.item() / (step + 1), level_results



# save checkpoint
def save_finetune_ckpt(model, optimizer, loss, epoch, step, save_path, filename_pre, lr_scheduler=None,
                       result_dict=None, logger=None):
    log = logger.info if logger is not None else print
    model_cpu = {k: v.cpu() for k, v in model.state_dict().items()}
    lr_scheduler = None if lr_scheduler is None else lr_scheduler.state_dict()
    state = {
        'epoch': epoch,
        'step': step,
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


def load_views_data_list(args, dataroot, filenames):
    data = pd.read_csv(f'{args.dataroot}/{args.dataset}.csv')

    split_data = load(f"{args.dataroot}/scaffold/{args.dataset}_{args.type}.npz")

    train_index = split_data['train']
    test_index = split_data['test']
    val_index = split_data['val']

    train_labels = data.iloc[train_index][args.label].tolist()
    valid_labels = data.iloc[val_index][args.label].tolist()
    test_labels = data.iloc[test_index][args.label].tolist()

    train_acceptor_cid = data.iloc[train_index]["acceptor_index"].tolist()
    val_acceptor_cid = data.iloc[val_index]["acceptor_index"].tolist()
    test_acceptor_cid = data.iloc[test_index]["acceptor_index"].tolist()

    train_donor_cid = data.iloc[train_index]["donor_index"].tolist()
    val_donor_cid = data.iloc[val_index]["donor_index"].tolist()
    test_donor_cid = data.iloc[test_index]["donor_index"].tolist()

    train_acceptor_path_list = [[f"{dataroot}/acceptor/video/{cid}/{filename}" for filename in filenames] for cid in train_acceptor_cid]
    train_donor_path_list = [[f"{dataroot}/donor/video/{cid}/{filename}" for filename in filenames] for cid in train_donor_cid]

    valid_acceptor_path_list = [[f"{dataroot}/acceptor/video/{cid}/{filename}" for filename in filenames] for
                                     cid in val_acceptor_cid]
    valid_donor_path_list = [[f"{dataroot}/donor/video/{cid}/{filename}" for filename in filenames] for
                                     cid in val_donor_cid]

    test_acceptor_path_list = [[f"{dataroot}/acceptor/video/{cid}/{filename}" for filename in filenames] for
                                     cid in test_acceptor_cid]
    test_donor_path_list = [[f"{dataroot}/donor/video/{cid}/{filename}" for filename in filenames] for
                                     cid in test_donor_cid]

    return train_index, train_acceptor_path_list, train_donor_path_list, train_labels, \
        val_index, valid_acceptor_path_list, valid_donor_path_list, valid_labels, \
        test_index, test_acceptor_path_list, test_donor_path_list, test_labels


def main(args):
    ########################## basic
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)

    sys.stdout = Logger(args.log_dir + f"/finetuning_{args.dataset}.log")

    # gpus
    device, device_ids = setup_device(args.ngpu)

    # fix random seeds
    fix_train_random_seed(args.runseed)

    ######################### basic information of data
    min_value = np.inf
    valid_select = "min"

    eval_metric = "mae"
    # criterion = nn.MSELoss()
    criterion = nn.SmoothL1Loss()

    ########################## load dataset
    if args.close_image_aug:
        train_transforms = simple_transforms_no_aug(mean_std=(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
        eval_transforms = simple_transforms_no_aug(mean_std=(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    else:
        train_transforms = simple_transforms_for_train(resize=args.imageSize,
                                                       mean_std=(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
        eval_transforms = transforms_for_eval(resize=(args.imageSize, args.imageSize),
                                              img_size=(args.imageSize, args.imageSize),
                                              mean_std=(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))


    if args.n_view == 6:
        filenames = ["x_0.png", "x_180.png", "x_-90.png", "x_90.png", "y_-90.png", "y_90.png"]
        print("use args.n_view=6")

    train_index, train_acceptor_path_list, train_donor_path_list, train_labels, \
        val_index, valid_acceptor_path_list, valid_donor_path_list, valid_labels, \
        test_index, test_acceptor_path_list, test_donor_path_list, test_labels = load_views_data_list(
        args, args.dataroot, filenames)

    mean, std = np.mean(train_labels), np.std(train_labels)

    train_Dataset = FinetuneEDDataset(train_acceptor_path_list, train_donor_path_list,
                                        labels=train_labels,
                                        indexs=train_index, transforms=train_transforms,
                                        n_view=args.n_view, ret_index=True)
    valid_Dataset = FinetuneEDDataset(valid_acceptor_path_list, valid_donor_path_list,
                                        labels=valid_labels,
                                        indexs=val_index, transforms=eval_transforms,
                                        n_view=args.n_view, ret_index=True)
    test_Dataset = FinetuneEDDataset(test_acceptor_path_list, test_donor_path_list,
                                       labels=test_labels,
                                       indexs=test_index, transforms=eval_transforms,
                                       n_view=args.n_view, ret_index=True)
    train_dataloader = DataLoader(train_Dataset, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                  pin_memory=True)
    valid_dataloader = DataLoader(valid_Dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                  pin_memory=True)
    test_dataloader = DataLoader(test_Dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                 pin_memory=True)

    ########################## load model
    print("add mlp [{}] for downstream task".format(args.arch))
    VisionED = EDPredictor(model_name=args.model_name, head_arch="none", num_tasks=None, pretrained=True)
    num_features = VisionED.in_features

    finetuneClassifier = FinetuneClassifier(in_features=num_features*2, num_tasks=1, arch=args.arch)


    # Resume weights
    if args.resume is not None and args.resume != "None":
        load_flag, resume_desc = load_pretrained_component(VisionED, args.resume, args.model_key, consistency=False,
                                                           logger=None)
        assert load_flag, "error in loading pretrained model {}.".format(args.resume)
        print("[resume description] {}".format(resume_desc))

    model_params_num = cal_torch_model_params(VisionED, unit="M")
    # print(VisionED)
    print("VisionED: {}".format(model_params_num))

    # Loss and optimizer
    optim_params = [{"params": VisionED.parameters()},
                    {"params": finetuneClassifier.parameters()},]

    optimizer = SGD(optim_params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    # model with gpu
    if len(device_ids) > 1:
        print("starting multi-gpu.")
        VisionED = torch.nn.DataParallel(VisionED, device_ids=device_ids).cuda()
    else:
        VisionED = VisionED.to(device)
        finetuneClassifier = finetuneClassifier.to(device)

    ########################## train
    results = {'highest_valid': min_value,
               'final_train': min_value,
               'final_test': min_value,
               'highest_train': min_value,
               'test_data_dict':None,
               'highest_valid_desc': None,
               "final_train_desc": None,
               "final_test_desc": None,
               }

    early_stop = 0
    patience = 50
    for epoch in range(args.start_epoch, args.epochs):
        tqdm_train_desc, tqdm_eval_train_desc, tqdm_eval_val_desc, tqdm_eval_test_desc = get_tqdm_desc(args.dataset,
                                                                                                       epoch)
        # if isinstance(VisionED, RegMeanStdWrapper):
        #     VisionED.set_train()
        VisionED.train()
        finetuneClassifier.train()

        # ================= train one epoch
        assert args.task_type in ["classification", "regression"]

        accu_loss = torch.zeros(1).to(device)  # 累计损失
        optimizer.zero_grad()

        sample_num = 0
        len_data = len(train_dataloader)
        stop_step = len_data // args.eval_step
        train_dataloader = tqdm(train_dataloader, desc=tqdm_train_desc)
        for step, data in enumerate(train_dataloader):

            a_images, d_images, labels, _ = data
            a_images, d_images, labels = a_images.to(device), d_images.to(device), labels.to(device)

            sample_num += a_images.shape[0]

            feat1, feat2 = VisionED(a_images), VisionED(d_images)

            pair_feat = torch.cat([feat1, feat2], dim=1)

            pred = finetuneClassifier(pair_feat)

            labels = labels.view(pred.shape).to(torch.float64)

            loss = criterion(pred.double(), (labels - mean) / std)


            loss.backward()
            accu_loss += loss.detach()

            train_dataloader.desc = "[train epoch {}] loss: {:.3f}".format(epoch, accu_loss.item() / (step + 1))

            if not torch.isfinite(loss):
                print('WARNING: non-finite loss, ending training ', loss)
                sys.exit(1)

            optimizer.step()
            optimizer.zero_grad()

            # ================= eval one epoch
            if step != 0 and (step % stop_step == 0 or step == len_data - 1):
                loss = accu_loss.item() / (step + 1)

                eval_train = False
                if not eval_train:
                    train_loss, train_results, train_data_dict = loss, {eval_metric.upper(): "no evaluate"}, None
                else:
                    train_loss, train_results, train_data_dict = evaluate_on_video(model=VisionED, finetuneClassifier=finetuneClassifier,
                                                                                   data_loader=train_dataloader,
                                                                                   criterion=criterion,
                                                                                   device=device,
                                                                                   n_view=args.n_view,
                                                                                   task_type=args.task_type,
                                                                                   return_data_dict=True,
                                                                                   tqdm_desc=tqdm_eval_train_desc)
                val_loss, val_results, val_data_dict = evaluate_on_video(model=VisionED, finetuneClassifier=finetuneClassifier,
                                                                         data_loader=valid_dataloader,
                                                                         criterion=criterion, device=device,
                                                                         n_view=args.n_view,
                                                                         task_type=args.task_type,
                                                                         inverse_scale_mean_std=(mean, std),
                                                                         return_data_dict=True,
                                                                         tqdm_desc=tqdm_eval_val_desc)
                test_loss, test_results, test_data_dict = evaluate_on_video(model=VisionED, finetuneClassifier=finetuneClassifier,
                                                                            data_loader=test_dataloader,
                                                                            criterion=criterion, device=device,
                                                                            n_view=args.n_view,
                                                                            task_type=args.task_type,
                                                                            inverse_scale_mean_std=(mean, std),
                                                                            return_data_dict=True,
                                                                            tqdm_desc=tqdm_eval_test_desc)

                train_result = train_results[eval_metric.upper()]
                valid_result = val_results[eval_metric.upper()]
                test_result = test_results[eval_metric.upper()]

                print({"dataset": args.dataset, "epoch": epoch, "step": step, "early_stop": early_stop, "Loss": train_loss,
                       'Train': train_result, 'Validation': valid_result, 'Test': test_result, 'test_data_dict': test_data_dict})

                if eval_train:
                    if is_left_better_right(train_result, results['highest_train'], standard=valid_select):
                        results['highest_train'] = train_result

                if is_left_better_right(valid_result, results['highest_valid'], standard=valid_select):
                    results['highest_valid'] = valid_result
                    results['final_train'] = train_result
                    results['final_test'] = test_result
                    results['test_data_dict'] = test_data_dict

                    results['highest_valid_desc'] = val_results
                    results['final_train_desc'] = train_results
                    results['final_test_desc'] = test_results

                    if args.save_finetune_ckpt == 1:
                        save_finetune_ckpt(VisionED, optimizer, round(train_loss, 4), epoch, step, args.log_dir,
                                           "VisionED", lr_scheduler=None, result_dict=results, logger=None)
                        save_finetune_ckpt(FinetuneClassifier, optimizer, round(train_loss, 4), epoch, step, args.log_dir,
                                           "FinetuneClassifier", lr_scheduler=None, result_dict=results, logger=None)

                    early_stop = 0
                else:
                    early_stop += 1
                    if early_stop > patience:
                        break

                if isinstance(VisionED, RegMeanStdWrapper):
                    VisionED.set_train()
                VisionED.train()

    print("results: {}\n".format(results))


if __name__ == '__main__':
    args = parse_args()

    print(args.log_dir)
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)
    main(args)
