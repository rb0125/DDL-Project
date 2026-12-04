# Motion Transformer (MTR): https://arxiv.org/abs/2209.13508
# Published at NeurIPS 2022
# Written by Shaoshuai Shi 
# All Rights Reserved

import glob
import os
import tempfile

import torch
import tqdm
from mtr.utils import tensor_parallel


def train_one_epoch(model, optimizer, train_loader, accumulated_iter, optim_cfg,
                    rank, tbar, total_it_each_epoch, dataloader_iter, tb_log=None, leave_pbar=False, scheduler=None, show_grad_curve=False,
                    logger=None, logger_iter_interval=50, cur_epoch=None, total_epochs=None, ckpt_save_dir=None, ckpt_save_time_interval=300, benchmark=None):
    if total_it_each_epoch == len(train_loader):
        dataloader_iter = iter(train_loader)

    optimizer, optimizer_2 = optimizer if isinstance(optimizer, list) else (optimizer, None)

    if rank == 0:
        pbar = tqdm.tqdm(total=total_it_each_epoch, leave=leave_pbar, desc='train', dynamic_ncols=True)

    start_it = accumulated_iter % total_it_each_epoch

    for cur_it in range(start_it, total_it_each_epoch):
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(train_loader)
            batch = next(dataloader_iter)
            print('new iters')

        if scheduler is not None:
            try:
                scheduler.step(accumulated_iter)
            except:
                scheduler.step()

        try:
            cur_lr = float(optimizer.lr)
        except:
            cur_lr = optimizer.param_groups[0]['lr']

        # Measure forward, backward, clipping and optimizer updates as one step.
        if benchmark is not None:
            benchmark.start_step()
        model.train()
        optimizer.zero_grad()
        if optimizer_2 is not None:
            optimizer_2.zero_grad()

        loss, tb_dict, disp_dict = model(batch)

        loss.backward()

        # identical to torch's clip_grad_norm_ without TP; with TP the norm of sharded params is summed over the TP group
        total_norm = tensor_parallel.clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP)

        optimizer.step()

        if optimizer_2 is not None:
            optimizer_2.step()

        if benchmark is not None:
            benchmark.end_step(batch['batch_size'], loss.item())

        accumulated_iter += 1
        disp_dict.update({'loss': loss.item(), 'lr': cur_lr})

        # log to console and tensorboard
        if rank == 0:
            if accumulated_iter % logger_iter_interval == 0 or cur_it == start_it or cur_it + 1 == total_it_each_epoch:
                trained_time_past_all = tbar.format_dict['elapsed']
                second_each_iter = pbar.format_dict['elapsed'] / max(cur_it - start_it + 1, 1.0)

                trained_time_each_epoch = pbar.format_dict['elapsed']
                remaining_second_each_epoch = second_each_iter * (total_it_each_epoch - cur_it)
                remaining_second_all = second_each_iter * ((total_epochs - cur_epoch) * total_it_each_epoch - cur_it)

                disp_str = ', '.join([f'{key}={val:.3f}' for key, val in disp_dict.items() if key != 'lr'])
                disp_str += f', lr={disp_dict["lr"]}'
                batch_size = batch.get('batch_size', None)
                logger.info(f'epoch: {cur_epoch}/{total_epochs}, acc_iter={accumulated_iter}, cur_iter={cur_it}/{total_it_each_epoch}, batch_size={batch_size}, iter_cost={second_each_iter:.2f}s, '
                            f'time_cost(epoch): {tbar.format_interval(trained_time_each_epoch)}/{tbar.format_interval(remaining_second_each_epoch)}, '
                            f'time_cost(all): {tbar.format_interval(trained_time_past_all)}/{tbar.format_interval(remaining_second_all)}, '
                            f'{disp_str}')

            if tb_log is not None:
                tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)
                for key, val in tb_dict.items():
                    tb_log.add_scalar('train/' + key, val, accumulated_iter)
                tb_log.add_scalar('train/total_norm', total_norm, accumulated_iter)
                if show_grad_curve:
                    for key, val in model.named_parameters():
                        key = key.replace('.', '/')
                        tb_log.add_scalar('train_grad/' + key, val.grad.abs().max().item(), accumulated_iter)


    if rank == 0:
        pbar.close()
    return accumulated_iter


def learning_rate_decay(i_epoch, optimizer, optim_cfg):
    if isinstance(optimizer, list):
        optimizer, optimizer_2 = optimizer

    if i_epoch > 0 and i_epoch % 5 == 0:
        for p in optimizer.param_groups:
            p['lr'] *= 0.3

    if optim_cfg.OPTIMIZER == 'complete_traj':
        if i_epoch > 0 and i_epoch % 5 == 0:
            for p in optimizer_2.param_groups:
                p['lr'] *= 0.3


def train_model(model, optimizer, train_loader, optim_cfg,
                start_epoch, total_epochs, start_iter, rank, ckpt_save_dir, train_sampler=None,
                ckpt_save_interval=1, max_ckpt_save_num=50, merge_all_iters_to_one_epoch=False, tb_log=None,
                scheduler=None, test_loader=None, logger=None, eval_output_dir=None, cfg=None, dist_train=False,
                logger_iter_interval=50, ckpt_save_time_interval=300, benchmark=None):
    accumulated_iter = start_iter
    validation_metrics = {}
    with tqdm.trange(start_epoch, total_epochs, desc='epochs', dynamic_ncols=True, leave=(rank == 0)) as tbar:
        total_it_each_epoch = len(train_loader)
        if merge_all_iters_to_one_epoch:
            assert hasattr(train_loader.dataset, 'merge_all_iters_to_one_epoch')
            train_loader.dataset.merge_all_iters_to_one_epoch(merge=True, epochs=total_epochs)
            total_it_each_epoch = len(train_loader) // max(total_epochs, 1)

        dataloader_iter = iter(train_loader)
        for cur_epoch in tbar:
            torch.cuda.empty_cache()
            if train_sampler is not None:
                train_sampler.set_epoch(cur_epoch)

            if scheduler is None:
                learning_rate_decay(cur_epoch, optimizer, optim_cfg)

            # train one epoch
            accumulated_iter = train_one_epoch(
                model, optimizer, train_loader,
                accumulated_iter=accumulated_iter, optim_cfg=optim_cfg,
                rank=rank, tbar=tbar, tb_log=tb_log,
                leave_pbar=(cur_epoch + 1 == total_epochs),
                total_it_each_epoch=total_it_each_epoch,
                dataloader_iter=dataloader_iter,
                scheduler=scheduler, cur_epoch=cur_epoch, total_epochs=total_epochs,
                logger=logger, logger_iter_interval=logger_iter_interval,
                ckpt_save_dir=ckpt_save_dir, ckpt_save_time_interval=ckpt_save_time_interval, benchmark=benchmark
            )

            # Save only completed epochs so recovery never skips unread batches.
            trained_epoch = cur_epoch + 1
            # With TP every rank of the first TP group helps gather the weight shards.
            if tensor_parallel.is_checkpoint_participant(rank):
                state = checkpoint_state(model, optimizer, trained_epoch, accumulated_iter, scheduler)
                if rank == 0:
                    ckpt_name = ckpt_save_dir / ('checkpoint_epoch_%d' % trained_epoch)
                    save_checkpoint(state, filename=ckpt_name)
                    # Remove old checkpoints only after the new checkpoint is safely replaced.
                    ckpt_list = glob.glob(str(ckpt_save_dir / 'checkpoint_epoch_*.pth'))
                    ckpt_list.sort(key=os.path.getmtime)
                    for old_checkpoint in ckpt_list[:-max(2, max_ckpt_save_num)]:
                        os.remove(old_checkpoint)

            # eval the model
            if test_loader is not None and (trained_epoch % ckpt_save_interval == 0 or trained_epoch in [1, 2, 4] or trained_epoch > total_epochs - 10):
                from eval_utils.eval_utils import eval_one_epoch

                pure_model = model
                torch.cuda.empty_cache()
                tb_dict = eval_one_epoch(
                    cfg, pure_model, test_loader, epoch_id=trained_epoch, logger=logger, dist_test=dist_train,
                    result_dir=eval_output_dir, save_to_file=False, logger_iter_interval=max(logger_iter_interval // 5, 1)
                )
                is_best = False
                if cfg.LOCAL_RANK == 0:
                    validation_metrics = {key: float(val) for key, val in tb_dict.items()}
                    for key, val in tb_dict.items():
                        tb_log.add_scalar('eval/' + key, val, trained_epoch)

                    if 'mAP' in tb_dict:
                        best_record_file = eval_output_dir / ('best_eval_record.txt')

                        try:
                            with open(best_record_file, 'r') as f:
                                best_src_data = f.readlines()

                            best_performance = best_src_data[-1].strip().split(' ')[-1]  # best_epoch_xx MissRate 0.xx
                            best_performance = float(best_performance)
                        except:
                            with open(best_record_file, 'a') as f:
                                pass
                            best_performance = -1


                        with open(best_record_file, 'a') as f:
                            print(f'epoch_{trained_epoch} mAP {tb_dict["mAP"]}', file=f)

                        if best_performance == -1 or tb_dict['mAP'] > float(best_performance):
                            is_best = True

                            with open(best_record_file, 'a') as f:
                                print(f'best_epoch_{trained_epoch} mAP {tb_dict["mAP"]}', file=f)
                        else:
                            with open(best_record_file, 'a') as f:
                                print(f'{best_src_data[-1].strip()}', file=f)
                    else:
                        raise NotImplementedError

                # save the best model (rank 0 decides; under TP the first TP group gathers the shards)
                if tensor_parallel.is_checkpoint_participant(cfg.LOCAL_RANK):
                    is_best = tensor_parallel.broadcast_flag(is_best)
                    if is_best:
                        state = checkpoint_state(model, epoch=cur_epoch, it=accumulated_iter)
                        if cfg.LOCAL_RANK == 0:
                            ckpt_name = ckpt_save_dir / 'best_model'
                            save_checkpoint(state, filename=ckpt_name)
                            logger.info(f'Save best model to {ckpt_name}')

    return validation_metrics


def model_state_to_cpu(model_state):
    model_state_cpu = type(model_state)()  # ordered dict
    for key, val in model_state.items():
        model_state_cpu[key] = val.cpu()
    return model_state_cpu


def checkpoint_state(model=None, optimizer=None, epoch=None, it=None, scheduler=None):
    """Under tensor parallelism this is a collective over the TP group (all its ranks must call it)."""
    if tensor_parallel.is_enabled():
        # the model is stored un-sharded, so the checkpoint can be loaded with any tp_size;
        # the optimizer state stays sharded (one entry per TP rank) and needs the same tp_size
        model_state = tensor_parallel.gather_full_state_dict(model) if model is not None else None
        optim_states = tensor_parallel.gather_optimizer_states(optimizer) if optimizer is not None else None
        try:
            import mtr
            version = 'mtr+' + mtr.__version__
        except:
            version = 'none'
        return {'epoch': epoch, 'it': it, 'model_state': model_state, 'optimizer_state': None,
                'optimizer_state_tp': optim_states, 'tp_size': tensor_parallel.get_tp_world_size(),
                'scheduler_state': scheduler.state_dict() if scheduler is not None else None,
                'epoch_complete': True, 'version': version}

    optim_state = optimizer.state_dict() if optimizer is not None else None
    if model is not None:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model_state = model_state_to_cpu(model.module.state_dict())
        else:
            model_state = model.state_dict()
    else:
        model_state = None

    try:
        import mtr
        version = 'mtr+' + mtr.__version__
    except:
        version = 'none'

    return {'epoch': epoch, 'it': it, 'model_state': model_state, 'optimizer_state': optim_state,
            'scheduler_state': scheduler.state_dict() if scheduler is not None else None,
            'epoch_complete': True, 'version': version}


def save_checkpoint(state, filename='checkpoint'):
    filename = '{}.pth'.format(filename)
    # A temporary file in the same directory makes replacement atomic on the filesystem.
    directory = os.path.dirname(os.path.abspath(filename))
    fd, temporary = tempfile.mkstemp(prefix='.checkpoint_', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, filename)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
