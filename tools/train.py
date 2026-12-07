# Motion Transformer (MTR): https://arxiv.org/abs/2209.13508
# Published at NeurIPS 2022
# Written by Shaoshuai Shi 
# All Rights Reserved

import _init_path
import argparse
import datetime
import glob
import os
from pathlib import Path
import math

import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_sched
from tensorboardX import SummaryWriter

from mtr.datasets import build_dataloader
from mtr.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file, experiment_group_path
from mtr.utils import common_utils, tensor_parallel
from mtr.utils.distributed import get_distributed_context
from mtr.utils.benchmark import TrainingBenchmark
from mtr.models import model as model_utils

from train_utils.train_utils import train_model


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config for training')

    parser.add_argument('--batch_size', type=int, default=None, required=False, help='batch size for training')
    parser.add_argument('--epochs', type=int, default=None, required=False, help='number of epochs to train for')
    parser.add_argument('--workers', type=int, default=8, help='number of workers for dataloader')
    parser.add_argument('--extra_tag', type=str, default='default', help='extra tag for this experiment')
    parser.add_argument('--ckpt', type=str, default=None, help='checkpoint to start from')
    parser.add_argument('--pretrained_model', type=str, default=None, help='pretrained_model')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none')
    parser.add_argument('--tcp_port', type=int, default=18888, help='tcp port for distrbuted training')
    parser.add_argument('--without_sync_bn', action='store_true', default=False, help='whether to use sync bn')
    parser.add_argument('--tf32', action='store_true', default=False,
                        help='allow TF32 for CUDA matmul/cuDNN (faster on A100, slightly lower precision); '
                             'use the same setting for every method being compared')
    parser.add_argument('--tp_size', type=int, default=1,
                        help='tensor parallel size: number of GPUs that split each transformer layer '
                             '(the remaining world_size // tp_size factor is data parallel)')
    parser.add_argument('--fix_random_seed', action='store_true', default=False, help='')
    parser.add_argument('--ckpt_save_interval', type=int, default=2, help='number of training epochs')
    parser.add_argument('--local_rank', type=int, default=None, help='local rank for distributed training')
    parser.add_argument('--max_ckpt_save_num', type=int, default=5, help='max number of saved checkpoint')
    parser.add_argument('--merge_all_iters_to_one_epoch', action='store_true', default=False, help='')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER,
                        help='set extra config keys if needed')

    parser.add_argument('--max_waiting_mins', type=int, default=0, help='max waiting minutes')
    parser.add_argument('--start_epoch', type=int, default=0, help='')
    parser.add_argument('--save_to_file', action='store_true', default=False, help='')
    parser.add_argument('--not_eval_with_train', action='store_true', default=False, help='')
    parser.add_argument('--skip_final_eval', action='store_true', default=False,
                        help='skip final evaluation (useful for training smoke tests)')
    parser.add_argument('--logger_iter_interval', type=int, default=50, help='')
    parser.add_argument('--ckpt_save_time_interval', type=int, default=300, help='in terms of seconds')

    parser.add_argument('--benchmark_output', type=str, default=None, help='write benchmark JSON to this path')
    parser.add_argument('--benchmark_warmup_steps', type=int, default=0, help='steps excluded from benchmark averages')
    parser.add_argument('--add_worker_init_fn', action='store_true', default=False, help='')
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = experiment_group_path(args.cfg_file)

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    return args, cfg


def build_optimizer(model, opt_cfg):
    if opt_cfg.OPTIMIZER == 'Adam':
        optimizer = torch.optim.Adam(
            [each[1] for each in model.named_parameters()],
            lr=opt_cfg.LR, weight_decay=opt_cfg.get('WEIGHT_DECAY', 0)
        )
    elif opt_cfg.OPTIMIZER == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=opt_cfg.LR, weight_decay=opt_cfg.get('WEIGHT_DECAY', 0))
    else:
        assert False

    return optimizer


def build_scheduler(optimizer, dataloader, opt_cfg, total_epochs, total_iters_each_epoch, last_epoch):
    decay_steps = [x * total_iters_each_epoch for x in opt_cfg.get('DECAY_STEP_LIST', [5, 10, 15, 20])]
    def lr_lbmd(cur_epoch):
        cur_decay = 1
        for decay_step in decay_steps:
            if cur_epoch >= decay_step:
                cur_decay = cur_decay * opt_cfg.LR_DECAY
        return max(cur_decay, opt_cfg.LR_CLIP / opt_cfg.LR)

    if opt_cfg.get('SCHEDULER', None) == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=2 * len(dataloader),
            T_mult=1,
            eta_min=max(1e-2 * opt_cfg.LR, 1e-6),
            last_epoch=-1,
        )
    elif opt_cfg.get('SCHEDULER', None) == 'lambdaLR':
        scheduler = lr_sched.LambdaLR(optimizer, lr_lbmd, last_epoch=last_epoch)
    elif opt_cfg.get('SCHEDULER', None) == 'linearLR':
        total_iters = total_iters_each_epoch * total_epochs
        scheduler = lr_sched.LinearLR(optimizer, start_factor=1.0, end_factor=opt_cfg.LR_CLIP / opt_cfg.LR, total_iters=total_iters, last_epoch=last_epoch)
    else:
        scheduler = None

    return scheduler


def main():
    args, cfg = parse_config()
    if args.launcher == 'none':
        assert args.tp_size == 1, 'tensor parallelism needs a distributed launcher (--launcher pytorch)'
        dist_train = False
        total_gpus = 1
        args.without_sync_bn = True
    else:
        if args.local_rank is None:
            args.local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl'
        )
        dist_train = True
        # build the tensor-parallel / data-parallel process groups (no-op for tp_size=1)
        tensor_parallel.initialize_model_parallel(args.tp_size)

    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Pure DDP uses the default group; with tensor parallelism the DP group holds one rank
    # per TP group, and ranks of the same TP group share a mini-batch.
    dist_context = get_distributed_context(dp_group=tensor_parallel.get_dp_group())
    data_parallel_size = dist_context.dp_world_size

    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % data_parallel_size == 0, 'Batch size should match the number of data-parallel replicas'
        args.batch_size = args.batch_size // data_parallel_size

    args.epochs = cfg.OPTIMIZATION.NUM_EPOCHS if args.epochs is None else args.epochs

    if args.fix_random_seed:
        common_utils.set_random_seed(666)
    tp_seed = None
    if tensor_parallel.is_enabled():
        # all ranks must build the *same* full model before it is sliced into shards
        tp_seed = tensor_parallel.sync_random_seed(666 if args.fix_random_seed else None)

    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    ckpt_dir = output_dir / 'ckpt'
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / ('log_train_%s.txt' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # log to file
    logger.info('**********************Start logging**********************')
    gpu_list = os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ.keys() else 'ALL'
    logger.info('CUDA_VISIBLE_DEVICES=%s' % gpu_list)

    if dist_train:
        logger.info('total_batch_size: %d' % (data_parallel_size * args.batch_size))
        logger.info('tensor_parallel_size: %d, data_parallel_size: %d' % (args.tp_size, data_parallel_size))
    logger.info('CUDA matmul TF32: %s, cuDNN TF32: %s' % (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)
    if cfg.LOCAL_RANK == 0:
        os.system('cp %s %s' % (args.cfg_file, output_dir))
    tb_log = SummaryWriter(log_dir=str(output_dir / 'tensorboard')) if cfg.LOCAL_RANK == 0 else None

    train_set, train_loader, train_sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers,
        logger=logger,
        training=True,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        total_epochs=args.epochs,
        add_worker_init_fn=args.add_worker_init_fn,
        dp_rank=dist_context.dp_rank, dp_world_size=dist_context.dp_world_size,
    )

    model = model_utils.MotionTransformer(config=cfg.MODEL)
    if not args.without_sync_bn:
        # BN statistics are synced over data-parallel replicas (TP ranks see identical data)
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model, process_group=tensor_parallel.get_dp_group())
    # shard the transformer layers across the TP group (no-op for tp_size=1)
    model = tensor_parallel.apply_tensor_parallel(model, logger=logger)
    model.cuda()
    if tp_seed is not None:
        # same dropout masks inside a TP group, different ones across data-parallel replicas
        tensor_parallel.set_dp_seed(tp_seed)

    optimizer = build_optimizer(model, cfg.OPTIMIZATION)

    # Resume from completed epochs only; legacy latest_model may be mid-epoch.
    start_epoch = it = 0
    resume_checkpoint = None
    if args.pretrained_model is not None:
        model.load_params_from_file(filename=args.pretrained_model, to_cpu=dist_train, logger=logger)

    if args.ckpt is not None:
        resume_checkpoint = args.ckpt
        if os.path.basename(resume_checkpoint) in ('latest_model.pth', 'best_model.pth'):
            raise ValueError('Resume requires a completed checkpoint_epoch_*.pth checkpoint')
    else:
        ckpt_list = glob.glob(str(ckpt_dir / 'checkpoint_epoch_*.pth'))
        ckpt_list.sort(key=os.path.getmtime, reverse=True)
        for candidate in ckpt_list:
            try:
                # Validate before choosing a fallback; all workers share the checkpoint directory.
                candidate_state = torch.load(candidate, map_location='cpu', weights_only=False)
                if tensor_parallel.optimizer_state_for_this_rank(candidate_state) is None:
                    raise ValueError('Checkpoint has no optimizer state usable with tp_size=%d' % args.tp_size)
                resume_checkpoint = candidate
                break
            except Exception as exc:
                logger.warning('Cannot use checkpoint %s: %s', candidate, exc)

    if resume_checkpoint is not None:
        it, start_epoch = model.load_params_with_optimizer(
            resume_checkpoint, to_cpu=dist_train, optimizer=optimizer, logger=logger
        )

    # Build the scheduler before restoring its state; optimizer state is restored again
    # because scheduler construction can change the optimizer's learning rate.
    scheduler = build_scheduler(
        optimizer, train_loader, cfg.OPTIMIZATION, total_epochs=args.epochs,
        total_iters_each_epoch=len(train_loader), last_epoch=-1
    )
    if resume_checkpoint is not None:
        resume_state = torch.load(resume_checkpoint, map_location='cpu', weights_only=False)
        optimizer.load_state_dict(tensor_parallel.optimizer_state_for_this_rank(resume_state))
        if scheduler is not None and resume_state.get('scheduler_state') is not None:
            scheduler.load_state_dict(resume_state['scheduler_state'])
        elif scheduler is not None:
            logger.warning('Legacy checkpoint has no scheduler state; schedule will be reconstructed from the iteration count')

    model.train()  # before wrap to DistributedDataParallel to support to fix some parameters

    if dist_train:
        # Synchronize matching model replicas only within the chosen DP group
        # (the default group without tensor parallelism).
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[dist_context.local_rank],
            process_group=dist_context.dp_group, find_unused_parameters=True
        )
    logger.info(model)
    num_total_params = sum([x.numel() for x in model.parameters()])
    logger.info(f'Total number of parameters: {num_total_params}' + (' (on this TP rank)' if tensor_parallel.is_enabled() else ''))

    test_set, test_loader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers, logger=logger, training=False,
        dp_rank=dist_context.dp_rank, dp_world_size=dist_context.dp_world_size
    )

    eval_output_dir = output_dir / 'eval' / 'eval_with_train'
    eval_output_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------start training---------------------------
    logger.info('**********************Start training %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))
    benchmark = None
    if args.benchmark_output is not None:
        benchmark = TrainingBenchmark(
            dist_context, args.batch_size, args.benchmark_warmup_steps,
            start_epoch=start_epoch, target_epochs=args.epochs
        )
        benchmark.start()

    validation_metrics = train_model(
        model,
        optimizer,
        train_loader,
        optim_cfg=cfg.OPTIMIZATION,
        start_epoch=start_epoch,
        total_epochs=args.epochs,
        start_iter=it,
        rank=cfg.LOCAL_RANK,
        ckpt_save_dir=ckpt_dir,
        train_sampler=train_sampler,
        ckpt_save_interval=args.ckpt_save_interval,
        max_ckpt_save_num=args.max_ckpt_save_num,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        tb_log=tb_log,
        scheduler=scheduler,
        logger=logger,
        eval_output_dir=eval_output_dir,
        test_loader=test_loader if not args.not_eval_with_train else None,
        cfg=cfg, dist_train=dist_train, logger_iter_interval=args.logger_iter_interval,
        ckpt_save_time_interval=args.ckpt_save_time_interval, benchmark=benchmark
    )
    if benchmark is not None:
        result = benchmark.finish(validation_metrics=validation_metrics)
        if dist_context.global_rank == 0:
            # The benchmark counts data-parallel replicas ('gpu_count'); under tensor
            # parallelism each replica spans tp_size GPUs, so record the real layout too.
            result.update(
                tensor_parallel_size=args.tp_size, data_parallel_size=dist_context.dp_world_size,
                physical_gpu_count=dist_context.world_size,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            )
            benchmark_path = Path(args.benchmark_output)
            if start_epoch > 0:
                # A resumed segment must not overwrite an earlier benchmark.
                segment = os.environ.get('SLURM_JOB_ID', datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
                benchmark_path = benchmark_path.with_name(
                    f'{benchmark_path.stem}.resume_epoch_{start_epoch}_{segment}{benchmark_path.suffix}'
                )
            benchmark.save_json(result, benchmark_path)
            logger.info("Saved benchmark results to %s", benchmark_path)

    logger.info('**********************End training %s/%s(%s)**********************\n\n\n'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))


    if not args.skip_final_eval:
        # Evaluate the final in-memory model once; polling checkpoint files can hang
        # when the checkpoint was previously evaluated or no checkpoint exists.
        logger.info('**********************Start final evaluation**********************')
        from eval_utils.eval_utils import eval_one_epoch
        cfg.DATA_CONFIG.SAMPLE_INTERVAL.test = 1
        _, final_loader, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG, batch_size=args.batch_size,
            dist=dist_train, workers=args.workers, logger=logger, training=False,
            dp_rank=dist_context.dp_rank, dp_world_size=dist_context.dp_world_size
        )
        eval_one_epoch(
            cfg, model, final_loader, epoch_id=args.epochs, logger=logger,
            dist_test=dist_train, result_dir=eval_output_dir / 'final',
            save_to_file=args.save_to_file
        )
        logger.info('**********************End final evaluation**********************')
    if tb_log is not None:
        tb_log.close()
    if dist_train:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
