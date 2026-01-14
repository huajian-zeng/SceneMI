# Copyright (c) Meta Platforms, Inc. and affiliates.

import copy
import functools
import os
import time
from types import SimpleNamespace
import numpy as np

import blobfile as bf
import torch
from torch.optim import AdamW

from diffusion import logger
from utils import dist_util
from diffusion.fp16_util import MixedPrecisionTrainer
from diffusion.resample import LossAwareSampler, UniformSampler
from tqdm import tqdm
from diffusion.resample import create_named_schedule_sampler
from torch.cuda import amp
from utils.parser_util import TrainingOptions
from utils.model_util import load_model_wo_clip
from torch import nn

# Imports for evaluation during training
from data_loaders.get_data import DatasetConfig, get_dataset_loader
from scipy.spatial.distance import pdist
from eval.metrics.diversity import calculate_diversity


class TrainLoop:
    def __init__(self, args: TrainingOptions, train_platform, model: nn.Module,
                 diffusion, data):
        self.args = args
        self.dataset = args.dataset
        self.train_platform = train_platform
        self.model = model
        self.model_avg = None

        if args.avg_model_beta > 0:
            self.model_avg = copy.deepcopy(self.model)

        self.diffusion = diffusion
        self.cond_mode = model.cond_mode
        self.data = data
        self.batch_size = args.batch_size
        self.microbatch = args.batch_size  # deprecating this option
        self.lr = args.lr
        self.log_interval = args.log_interval
        self.save_interval = args.save_interval
        self.permanent_save_interval = getattr(args, 'permanent_save_interval', 50000)
        self.resume_checkpoint = args.resume_checkpoint

        self.use_fp16 = args.use_fp16  # deprecating this option
        self.fp16_scale_growth = 1e-3  # deprecating this option
        self.weight_decay = args.weight_decay
        self.lr_anneal_steps = args.lr_anneal_steps

        self.step = 0
        self.resume_step = 0
        self.global_batch = self.batch_size  # * dist.get_world_size()
        self.num_steps = args.num_steps
        self.num_epochs = self.num_steps // len(self.data) + 1

        self.sync_cuda = torch.cuda.is_available()

        # Set save_dir before _load_and_sync_parameters (needed for fine-tune detection)
        self.save_dir = args.save_dir
        self.overwrite = args.overwrite

        self._load_and_sync_parameters()

        if self.use_fp16:
            # using the new mixed precision trainer
            self.scaler = amp.GradScaler()
            # don't use in fp16
            self.mp_trainer = None
        else:
            self.mp_trainer = MixedPrecisionTrainer(
                model=self.model,
                use_fp16=self.use_fp16,
                fp16_scale_growth=self.fp16_scale_growth,
            )

        self.opt = AdamW(
            # with amp, we don't need to use the mp_trainer's master_params
            (self.model.parameters()
             if self.use_fp16 else self.mp_trainer.master_params),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=(0.9, args.adam_beta2),
        )

        # Only load optimizer state for resume (not fine-tune)
        if self.resume_step and not self.is_finetune:
            self._load_optimizer_state()
            # Model was resumed, either due to a restart or a checkpoint
            # being specified at the command line.

        self.device = torch.device("cpu")
        if torch.cuda.is_available() and dist_util.dev() != 'cpu':
            self.device = torch.device(dist_util.dev())

        # Check if using FlowMatching (continuous time, no discrete timesteps)
        self.is_flow_matching = not hasattr(diffusion, 'num_timesteps')

        if self.is_flow_matching:
            # FlowMatching samples time uniformly internally
            self.schedule_sampler = None
            self.schedule_sampler_type = None
        else:
            self.schedule_sampler_type = 'uniform'
            self.schedule_sampler = create_named_schedule_sampler(
                self.schedule_sampler_type, diffusion)

        self.eval_wrapper, self.eval_data, self.eval_gt_data = None, None, None

        # Initialize evaluation data loader if eval_during_training is enabled
        self.eval_data_loader = None
        if getattr(args, 'eval_during_training', False) and args.dataset == 'grab':
            self._init_eval_data_loader()

        # Early stopping state
        self.early_stop_patience = getattr(args, 'early_stop_patience', 5)
        self.early_stop_metric = getattr(args, 'early_stop_metric', 'mse')
        self.early_stop_min_delta = getattr(args, 'early_stop_min_delta', 0.0)
        self.early_stop_mode = getattr(args, 'early_stop_mode', 'min')
        self.best_metric = float('inf') if self.early_stop_mode == 'min' else float('-inf')
        self.patience_counter = 0
        self.should_stop = False

        self.use_ddp = False
        self.ddp_model = self.model

        # Track recent checkpoints for cleanup (keep only last 2)
        self.recent_checkpoints = []

    def _init_eval_data_loader(self):
        """Initialize evaluation data loader for validation during training."""
        print("Initializing evaluation data loader...")
        eval_conf = DatasetConfig(
            name=self.args.dataset,
            batch_size=min(self.args.eval_batch_size, 16),  # Smaller batch for eval
            num_frames=self.args.num_frames,
            split='test',  # Use test split for evaluation
            use_abs3d=self.args.abs_3d,
            traject_only=getattr(self.args, 'traj_only', False),
            use_random_projection=getattr(self.args, 'use_random_proj', False),
            random_projection_scale=getattr(self.args, 'random_proj_scale', 10),
            std_scale_shift=getattr(self.args, 'std_scale_shift', (1.0, 0.0)),
            drop_redundant=getattr(self.args, 'drop_redundant', False),
            data_repr=getattr(self.args, 'data_repr', 'diffh2o_representation_full'),
            mean_name=getattr(self.args, 'mean_name', 'Mean_diffh2o_full.npy'),
            std_name=getattr(self.args, 'std_name', 'Std_diffh2o_full.npy'),
            proj_matrix_name=getattr(self.args, 'proj_matrix_name', 'rand_proj_diffh2o_full.npy'),
            hands_only=getattr(self.args, 'hands_only', False),
            pre_grasp=getattr(self.args, 'pre_grasp', False),
            obj_only=getattr(self.args, 'obj_only', False),
            use_pca=getattr(self.args, 'use_pca', True),
            motion_enc_frames=getattr(self.args, 'motion_enc_frames', 0),
            wrist_only=getattr(self.args, 'wrist_only', False),
        )
        try:
            self.eval_data_loader = get_dataset_loader(eval_conf, shuffle=False)
            print(f"Evaluation data loader initialized with {len(self.eval_data_loader.dataset)} samples")
        except Exception as e:
            print(f"Warning: Failed to initialize evaluation data loader: {e}")
            self.eval_data_loader = None

    def _load_and_sync_parameters(self):
        resume_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        self.is_finetune = False  # Default: not fine-tuning

        if resume_checkpoint:
            # Detect if this is resume (same dir) or fine-tune (different dir)
            checkpoint_dir = os.path.dirname(os.path.abspath(resume_checkpoint))
            current_save_dir = os.path.abspath(self.save_dir)
            self.is_finetune = (checkpoint_dir != current_save_dir)

            if self.is_finetune:
                # Fine-tuning: start from step 0, don't load optimizer
                self.resume_step = 0
                logger.log(f"Fine-tuning from checkpoint: {resume_checkpoint}")
                logger.log(f"  Checkpoint dir: {checkpoint_dir}")
                logger.log(f"  Current save dir: {current_save_dir}")
                logger.log("  Starting from step 0, optimizer state will NOT be loaded.")
            else:
                # Resume: continue from checkpoint step
                self.resume_step = parse_resume_step_from_filename(resume_checkpoint)
                logger.log(f"Resuming training from checkpoint: {resume_checkpoint}...")
                logger.log(f"  Continuing from step {self.resume_step}")

            state_dict = dist_util.load_state_dict(
                resume_checkpoint, map_location=dist_util.dev())

            if 'model_avg' in state_dict:
                print('loading both model and model_avg')
                state_dict, state_dict_avg = state_dict['model'], state_dict[
                    'model_avg']
                load_model_wo_clip(self.model, state_dict)
                load_model_wo_clip(self.model_avg, state_dict_avg)
            else:
                load_model_wo_clip(self.model, state_dict)
                if self.args.avg_model_beta > 0:
                    # in case we load from a legacy checkpoint, just copy the model
                    print('loading model_avg from model')
                    self.model_avg.load_state_dict(self.model.state_dict())

            # self.model.load_state_dict(
            #     dist_util.load_state_dict(
            #         resume_checkpoint, map_location=dist_util.dev()
            #     )
            # )

    def _load_optimizer_state(self):
        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        opt_checkpoint = bf.join(bf.dirname(main_checkpoint),
                                 f"opt{self.resume_step:09}.pt")
        if bf.exists(opt_checkpoint):
            logger.log(
                f"loading optimizer state from checkpoint: {opt_checkpoint}")
            state_dict = dist_util.load_state_dict(
                opt_checkpoint, map_location=dist_util.dev())

            if self.use_fp16:
                if 'scaler' not in state_dict:
                    print("scaler state not found ... not loading it.")
                else:
                    # load grad scaler state
                    self.scaler.load_state_dict(state_dict['scaler'])
                    # for the rest
                    state_dict = state_dict['opt']

            # Check if optimizer state matches current model parameters
            # When fine-tuning with new modules, skip optimizer state loading
            current_num_params = sum(len(g['params']) for g in self.opt.param_groups)
            saved_num_params = sum(len(g['params']) for g in state_dict['param_groups'])

            if current_num_params != saved_num_params:
                print(f"Optimizer state mismatch: current model has {current_num_params} params, "
                      f"checkpoint has {saved_num_params} params.")
                print("Skipping optimizer state loading (fine-tuning with new modules).")
                print("New modules will start with fresh optimizer state.")
                return

            tgt_wd = self.opt.param_groups[0]['weight_decay']
            print('target weight decay:', tgt_wd)
            self.opt.load_state_dict(state_dict)
            print('loaded weight decay (will be replaced):',
                  self.opt.param_groups[0]['weight_decay'])
            # preserve the weight decay parameter
            for group in self.opt.param_groups:
                group['weight_decay'] = tgt_wd

    def run_loop(self):
        print('train steps:', self.num_steps)
        for epoch in range(self.num_epochs):
            print(f'Starting epoch {epoch}')
            for motion, cond in tqdm(self.data):
                if not (not self.lr_anneal_steps or
                        self.step + self.resume_step < self.lr_anneal_steps):
                    break

                # Check for early stopping
                if self.should_stop:
                    print(f'\nEarly stopping at step {self.step + self.resume_step}')
                    print(f'Best {self.early_stop_metric}: {self.best_metric}')
                    break

                if self.args.drop_redundant:
                    non_redundant_idcs = np.concatenate([np.arange(0, 3), np.arange(63, 66), np.arange(126, 186), np.arange(motion.shape[1]-15, motion.shape[1])])
                    motion_target = motion.clone()
                    motion = motion[:,non_redundant_idcs]
                motion = motion.to(self.device)
                cond['y'] = {
                    key: val.to(self.device) if torch.is_tensor(val) else val
                    for key, val in cond['y'].items()
                }

                if self.args.drop_redundant:
                    cond['y']['motion_target'] =  motion_target.to(self.device)

                # Extract grasp trajectory for cross-attention conditioning
                # (only for interaction model with grasp conditioning enabled)
                if getattr(self.args, 'use_grasp_condition', False):
                    n_grasp_frames = getattr(self.args, 'max_frames_grasp', 50)
                    grasp_feature_dim = getattr(self.args, 'grasp_feature_dim', 108)
                    # motion shape: [bs, features, 1, T] or [bs, features, T]
                    if motion.dim() == 4:
                        # Extract grasp portion: [bs, features, 1, n_grasp] -> [bs, n_grasp, features]
                        grasp_traj = motion[:, :grasp_feature_dim, :, :n_grasp_frames]
                        grasp_traj = grasp_traj.squeeze(2).permute(0, 2, 1)  # [bs, n_grasp, features]
                    else:
                        # [bs, features, T] -> [bs, n_grasp, features]
                        grasp_traj = motion[:, :grasp_feature_dim, :n_grasp_frames]
                        grasp_traj = grasp_traj.permute(0, 2, 1)
                    cond['y']['grasp_trajectory'] = grasp_traj

                self.run_step(motion, cond)
                if self.step % self.log_interval == 0:
                    for k, v in logger.get_current().name2val.items():
                        if k == 'loss':
                            print('step[{}]: loss[{:0.5f}]'.format(
                                self.step + self.resume_step, v))

                        if k in ['step', 'samples'] or '_q' in k:
                            continue
                        else:
                            self.train_platform.report_scalar(
                                name=k,
                                value=v,
                                iteration=self.step + self.resume_step,
                                group_name='Loss')

                if self.step % self.save_interval == 0:
                    self.save()
                    self.model.eval()
                    if self.args.avg_model_beta > 0 and self.model_avg is not None:
                        self.model_avg.eval()

                    # Run evaluation during training if enabled
                    self.evaluate()

                    self.model.train()
                    if self.args.avg_model_beta > 0 and self.model_avg is not None:
                        self.model_avg.train()

                    # Check for early stopping after evaluation
                    if self.should_stop:
                        print(f'\nEarly stopping at step {self.step + self.resume_step}')
                        print(f'Best {self.early_stop_metric}: {self.best_metric}')
                        return

                    # Run for a finite amount of time in integration tests.
                    if os.environ.get("DIFFUSION_TRAINING_TEST",
                                      "") and self.step > 0:
                        return
                self.step += 1

            # Check for early stopping at epoch end
            if self.should_stop:
                break

            if not (not self.lr_anneal_steps
                    or self.step + self.resume_step < self.lr_anneal_steps):
                break

        # Save the last checkpoint if it wasn't already saved.
        if (self.step - 1) % self.save_interval != 0:
            self.save()
            self.evaluate()

        # Print final summary
        if self.should_stop:
            print(f'\n{"="*60}')
            print(f'Training stopped early at step {self.step + self.resume_step}')
            print(f'Best model saved with {self.early_stop_metric}: {self.best_metric}')
            print(f'{"="*60}')

    def evaluate(self):
        """Run evaluation during training if enabled."""
        if not getattr(self.args, 'eval_during_training', False):
            return

        if self.eval_data_loader is None:
            return

        start_eval = time.time()
        print(f'\n{"="*60}')
        print(f'Running evaluation at step {self.step + self.resume_step}')
        print(f'{"="*60}')

        try:
            eval_metrics = self._run_evaluation()

            # Report metrics to train_platform
            for metric_name, metric_value in eval_metrics.items():
                if isinstance(metric_value, (int, float, np.floating)):
                    self.train_platform.report_scalar(
                        name=metric_name,
                        value=float(metric_value),
                        iteration=self.step + self.resume_step,
                        group_name='Eval'
                    )
                    print(f'  {metric_name}: {metric_value:.6f}')

            # Check for improvement and handle early stopping
            self._check_early_stopping(eval_metrics)

            # Append evaluation log to single file
            log_file = os.path.join(self.save_dir, 'eval.log')
            with open(log_file, 'a') as f:
                f.write(f'\n{"="*60}\n')
                f.write(f'Step: {self.step + self.resume_step}\n')
                f.write(f'Best {self.early_stop_metric}: {self.best_metric}\n')
                f.write(f'Patience counter: {self.patience_counter}/{self.early_stop_patience}\n')
                for k, v in eval_metrics.items():
                    f.write(f'{k}: {v}\n')

        except Exception as e:
            print(f'Warning: Evaluation failed with error: {e}')
            import traceback
            traceback.print_exc()

        end_eval = time.time()
        print(f'Evaluation time: {(end_eval - start_eval) / 60:.2f} min')
        print(f'{"="*60}\n')

    def _check_early_stopping(self, eval_metrics):
        """Check if the monitored metric has improved and handle early stopping."""
        if self.early_stop_patience <= 0:
            return  # Early stopping disabled

        current_metric = eval_metrics.get(self.early_stop_metric)
        if current_metric is None:
            print(f'Warning: Early stop metric "{self.early_stop_metric}" not found in eval_metrics')
            return

        # Check if metric improved
        improved = False
        if self.early_stop_mode == 'min':
            if current_metric < self.best_metric - self.early_stop_min_delta:
                improved = True
        else:  # mode == 'max'
            if current_metric > self.best_metric + self.early_stop_min_delta:
                improved = True

        if improved:
            print(f'  [Best] {self.early_stop_metric} improved: {self.best_metric:.6f} -> {current_metric:.6f}')
            self.best_metric = current_metric
            self.patience_counter = 0
            # Save best model
            self._save_best_model()
        else:
            self.patience_counter += 1
            print(f'  [No improvement] {self.early_stop_metric}: {current_metric:.6f} (best: {self.best_metric:.6f})')
            print(f'  Patience: {self.patience_counter}/{self.early_stop_patience}')

            if self.patience_counter >= self.early_stop_patience:
                print(f'\n  Early stopping triggered after {self.patience_counter} evaluations without improvement')
                self.should_stop = True

    def _save_best_model(self):
        """Save the current model and optimizer as the best."""
        def del_clip(state_dict):
            clip_weights = [e for e in state_dict.keys() if e.startswith('clip_model.')]
            for e in clip_weights:
                del state_dict[e]

        if self.use_fp16:
            state_dict = self.model.state_dict()
        else:
            state_dict = self.mp_trainer.master_params_to_state_dict(
                self.mp_trainer.master_params)
        del_clip(state_dict)

        if self.args.avg_model_beta > 0 and self.model_avg is not None:
            state_dict_avg = self.model_avg.state_dict()
            del_clip(state_dict_avg)
            state_dict = {'model': state_dict, 'model_avg': state_dict_avg}

        # Save best model
        best_model_path = bf.join(self.save_dir, "model_best.pt")
        logger.log(f"Saving best model to {best_model_path}...")
        with bf.BlobFile(best_model_path, "wb") as f:
            torch.save(state_dict, f)

        # Save best optimizer
        best_opt_path = bf.join(self.save_dir, "opt_best.pt")
        with bf.BlobFile(best_opt_path, "wb") as f:
            opt_state = self.opt.state_dict()
            if self.use_fp16:
                opt_state = {
                    'opt': opt_state,
                    'scaler': self.scaler.state_dict(),
                }
            torch.save(opt_state, f)

        # Save best model metadata
        best_meta_path = bf.join(self.save_dir, "model_best_meta.txt")
        with open(best_meta_path, 'w') as f:
            f.write(f'step: {self.step + self.resume_step}\n')
            f.write(f'metric: {self.early_stop_metric}\n')
            f.write(f'value: {self.best_metric}\n')

    def _compute_validation_loss(self, model_for_eval):
        """
        Compute validation loss on the entire test set.

        Args:
            model_for_eval: Model to use for evaluation

        Returns:
            Dictionary of loss values
        """
        loss_all = {}
        num_batches = 0

        for motion_gt, cond in tqdm(self.eval_data_loader, desc='Computing val loss'):
            # Move data to device
            motion_gt = motion_gt.to(self.device)
            cond['y'] = {
                key: val.to(self.device) if torch.is_tensor(val) else val
                for key, val in cond['y'].items()
            }

            # For FlowMatching, time is sampled internally; for DDPM, use uniform sampling
            if self.is_flow_matching:
                t = None
            else:
                t = torch.randint(
                    0, self.diffusion.num_timesteps, (motion_gt.shape[0],),
                    device=self.device
                )

            # Compute loss
            if self.is_flow_matching:
                losses = self.diffusion.training_losses(
                    model_for_eval,
                    motion_gt,
                    model_kwargs=cond
                )
            else:
                losses = self.diffusion.training_losses(
                    model_for_eval,
                    motion_gt,
                    t,
                    model_kwargs=cond,
                    dataset=self.data.dataset
                )

            # Accumulate losses
            for k, v in losses.items():
                if k not in loss_all:
                    loss_all[k] = []
                loss_all[k].append(v.mean().item())

            num_batches += 1

        # Average losses
        val_losses = {f'val_{k}': np.mean(v) for k, v in loss_all.items()}
        return val_losses

    def _run_evaluation(self):
        """
        Compute evaluation metrics during training.

        By default (eval_full_metrics=False): Only compute validation loss (fast)
        With eval_full_metrics=True: Also compute diversity and other metrics (slow, requires sampling)

        Returns a dictionary of metric names to values.
        """
        eval_metrics = {}

        # Get model for evaluation (use EMA model if available)
        model_for_eval = self.model_avg if (
            self.args.avg_model_beta > 0 and self.model_avg is not None
        ) else self.model

        # Step 1: Always compute validation loss (fast)
        print('Computing validation loss...')
        val_losses = self._compute_validation_loss(model_for_eval)
        eval_metrics.update(val_losses)

        # Check if we should compute full metrics
        eval_full_metrics = getattr(self.args, 'eval_full_metrics', False)
        if not eval_full_metrics:
            print('Skipping full metrics computation (use --eval_full_metrics to enable)')
            return eval_metrics

        # Step 2: Generate samples and compute generation metrics (slow)
        print('Computing full metrics (diversity, MSE, etc.)...')

        # Determine number of samples: -1 means use all samples
        eval_num_samples = getattr(self.args, 'eval_num_samples', -1)
        total_samples = len(self.eval_data_loader.dataset)

        if eval_num_samples == -1:
            num_eval_samples = total_samples
        else:
            num_eval_samples = min(eval_num_samples, total_samples)

        num_batches = (num_eval_samples + self.args.eval_batch_size - 1) // self.args.eval_batch_size
        print(f'Generating samples: {num_eval_samples} samples ({num_batches} batches)')

        all_samples = []
        all_gt = []
        all_lengths = []
        batch_count = 0

        with torch.no_grad():
            for motion_gt, cond in tqdm(self.eval_data_loader, desc='Generating samples', total=num_batches):
                if batch_count >= num_batches:
                    break

                # Move data to device
                motion_gt = motion_gt.to(self.device)
                cond['y'] = {
                    key: val.to(self.device) if torch.is_tensor(val) else val
                    for key, val in cond['y'].items()
                }

                # Get motion dimensions
                batch_size = motion_gt.shape[0]
                n_frames = motion_gt.shape[-1]

                # Pass necessary functions to diffusion
                self.diffusion.data_get_mean_fn = self.data.dataset.t2m_dataset.get_std_mean
                self.diffusion.data_transform_fn = self.data.dataset.t2m_dataset.transform_th
                self.diffusion.data_inv_transform_fn = self.data.dataset.t2m_dataset.inv_transform_th

                # Generate samples - different interface for FlowMatching vs DDPM
                if self.is_flow_matching:
                    sample = self.diffusion.p_sample_loop(
                        model_for_eval,
                        (batch_size, model_for_eval.njoints, model_for_eval.nfeats, n_frames),
                        model_kwargs=cond,
                        device=self.device,
                        progress=False,
                    )
                else:
                    sample = self.diffusion.p_sample_loop(
                        model_for_eval,
                        (batch_size, model_for_eval.njoints, model_for_eval.nfeats, n_frames),
                        clip_denoised=False,
                        model_kwargs=cond,
                        skip_timesteps=0,
                        init_image=None,
                        progress=False,
                        dump_steps=None,
                        noise=None,
                        const_noise=False,
                        cond_fn=None,
                    )

                # Handle sample output format
                if isinstance(sample, list):
                    sample = sample[-1]

                all_samples.append(sample.cpu().numpy())
                all_gt.append(motion_gt.cpu().numpy())
                all_lengths.append(cond['y'].get('lengths', torch.tensor([n_frames] * batch_size)).cpu().numpy())

                batch_count += 1

        if len(all_samples) == 0:
            eval_metrics['eval_error'] = 1.0
            return eval_metrics

        # Concatenate all samples
        all_samples = np.concatenate(all_samples, axis=0)
        all_gt = np.concatenate(all_gt, axis=0)
        all_lengths = np.concatenate(all_lengths, axis=0)

        print(f'Generated {all_samples.shape[0]} samples, computing metrics...')

        # Step 3: Flatten features for metrics computation
        batch_size = all_samples.shape[0]
        samples_flat = all_samples.reshape(batch_size, -1)
        gt_flat = all_gt.reshape(batch_size, -1)

        # Convert to torch tensors
        samples_tensor = torch.from_numpy(samples_flat).float()
        gt_tensor = torch.from_numpy(gt_flat).float()

        # Step 4: Compute MSE
        mse = np.mean((all_samples - all_gt) ** 2)
        eval_metrics['mse'] = mse

        # Step 5: Compute diversity
        print('Computing diversity...')
        try:
            gen_diversity = calculate_diversity(samples_tensor)
            gt_diversity = calculate_diversity(gt_tensor)
            eval_metrics['diversity_gen'] = gen_diversity.item() if torch.is_tensor(gen_diversity) else gen_diversity
            eval_metrics['diversity_gt'] = gt_diversity.item() if torch.is_tensor(gt_diversity) else gt_diversity
        except Exception as e:
            print(f'Warning: Diversity computation failed: {e}')

        # Step 6: Compute smoothness
        velocities = np.diff(all_samples, axis=-1)
        accelerations = np.diff(velocities, axis=-1)
        smoothness = np.mean(np.abs(accelerations))
        eval_metrics['smoothness'] = smoothness

        # Step 7: Compute GT correlation
        correlations = []
        samples_flat_full = all_samples.reshape(all_samples.shape[0], -1)
        gt_flat_full = all_gt.reshape(all_gt.shape[0], -1)
        for i in range(min(len(samples_flat_full), len(gt_flat_full), 100)):
            corr = np.corrcoef(samples_flat_full[i], gt_flat_full[i])[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)
        if correlations:
            eval_metrics['gt_correlation'] = np.mean(correlations)

        # Step 8: Combined metric
        if 'gt_correlation' in eval_metrics and eval_metrics['gt_correlation'] > 0:
            mse_normalized = np.log1p(eval_metrics['mse'])
            eval_metrics['mse_corr_combined'] = mse_normalized / (eval_metrics['gt_correlation'] + 1e-6)

        return eval_metrics

    def run_step(self, batch, cond):
        self.forward_backward(batch, cond)

        # optimizer step
        if self.use_fp16:
            self.scaler.unscale_(self.opt)

            # gradient clipping
            if self.args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                               self.args.grad_clip)

            grad_norm, param_norm = compute_norms(self.model.parameters())
            logger.logkv('param_norm', param_norm)
            logger.logkv('grad_norm', grad_norm)

            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            # FP32, gradient clipping is done in the optimize call
            self.mp_trainer.optimize(self.opt)

        self.update_average_model()
        self._anneal_lr()
        self.log_step()

    def update_average_model(self):
        # update the average model using exponential moving average
        if self.args.avg_model_beta > 0:
            # master params are FP32
            params = self.model.parameters(
            ) if self.use_fp16 else self.mp_trainer.master_params
            for param, avg_param in zip(params, self.model_avg.parameters()):
                # avg = avg + (param - avg) * (1 - alpha)
                # avg = avg + param * (1 - alpha) - (avg - alpha * avg)
                # avg = alpha * avg + param * (1 - alpha)
                avg_param.data.mul_(self.args.avg_model_beta).add_(
                    param.data, alpha=1 - self.args.avg_model_beta)

    def forward_backward(self, batch, cond):
        if self.use_fp16:
            self.opt.zero_grad()
        else:
            self.mp_trainer.zero_grad()

        for i in range(0, batch.shape[0], self.microbatch):
            # Eliminates the microbatch feature
            assert i == 0
            assert self.microbatch == self.batch_size
            micro = batch
            micro_cond = cond
            last_batch = (i + self.microbatch) >= batch.shape[0]

            # For FlowMatching, time is sampled internally; for DDPM, use schedule_sampler
            if self.is_flow_matching:
                t = None
                weights = torch.ones(micro.shape[0], device=dist_util.dev())
            else:
                t, weights = self.schedule_sampler.sample(micro.shape[0],
                                                          dist_util.dev())

            # forward pass
            with amp.autocast(enabled=self.use_fp16, dtype=torch.float16):
                if self.is_flow_matching:
                    # FlowMatching: simplified interface
                    compute_losses = functools.partial(
                        self.diffusion.training_losses,
                        self.ddp_model,
                        micro,
                        model_kwargs=micro_cond)
                else:
                    # DDPM: original interface with t and dataset
                    compute_losses = functools.partial(
                        self.diffusion.training_losses,
                        self.ddp_model,
                        micro,
                        t,
                        model_kwargs=micro_cond,
                        dataset=self.data.dataset)

                if last_batch or not self.use_ddp:
                    losses = compute_losses()
                else:
                    with self.ddp_model.no_sync():
                        losses = compute_losses()

                if not self.is_flow_matching and isinstance(self.schedule_sampler, LossAwareSampler):
                    self.schedule_sampler.update_with_local_losses(
                        t, losses["loss"].detach())

                loss = (losses["loss"] * weights).mean()

            log_loss_dict(self.diffusion, t,
                          {k: v * weights
                           for k, v in losses.items()})

            # backward
            if self.use_fp16:
                self.scaler.scale(loss).backward()
            else:
                self.mp_trainer.backward(loss)

    def _anneal_lr(self):
        if not self.lr_anneal_steps:
            return
        frac_done = (self.step + self.resume_step) / self.lr_anneal_steps
        lr = self.lr * (1 - frac_done)
        for param_group in self.opt.param_groups:
            param_group["lr"] = lr

    def log_step(self):
        logger.logkv("step", self.step + self.resume_step)
        logger.logkv("samples",
                     (self.step + self.resume_step + 1) * self.global_batch)

    def ckpt_file_name(self):
        return f"model{(self.step+self.resume_step):09d}.pt"

    def save(self):
        def del_clip(state_dict):
            # Do not save CLIP weights
            clip_weights = [
                e for e in state_dict.keys() if e.startswith('clip_model.')
            ]
            for e in clip_weights:
                del state_dict[e]

        if self.use_fp16:
            state_dict = self.model.state_dict()
        else:
            state_dict = self.mp_trainer.master_params_to_state_dict(
                self.mp_trainer.master_params)
        del_clip(state_dict)

        if self.args.avg_model_beta > 0:
            # save both the model and the average model
            state_dict_avg = self.model_avg.state_dict()
            del_clip(state_dict_avg)
            state_dict = {'model': state_dict, 'model_avg': state_dict_avg}

        # Save model checkpoint
        logger.log(f"saving model...")
        model_filename = self.ckpt_file_name()
        model_path = bf.join(self.save_dir, model_filename)
        with bf.BlobFile(model_path, "wb") as f:
            torch.save(state_dict, f)

        # Save optimizer checkpoint
        opt_filename = f"opt{(self.step+self.resume_step):09d}.pt"
        opt_path = bf.join(self.save_dir, opt_filename)
        with bf.BlobFile(opt_path, "wb") as f:
            opt_state = self.opt.state_dict()
            if self.use_fp16:
                # with fp16 we also save the state dict
                opt_state = {
                    'opt': opt_state,
                    'scaler': self.scaler.state_dict(),
                }
            torch.save(opt_state, f)

        # Track and cleanup old checkpoints (keep only last 1)
        # But preserve checkpoints at permanent_save_interval (e.g., every 50000 steps)
        current_step = self.step + self.resume_step
        is_permanent = (current_step % self.permanent_save_interval == 0)

        if not is_permanent:
            # Only add to recent_checkpoints if not a permanent checkpoint
            self.recent_checkpoints.append((model_path, opt_path))

        while len(self.recent_checkpoints) > 1:
            old_model_path, old_opt_path = self.recent_checkpoints.pop(0)
            # Only delete if not the best model
            if bf.exists(old_model_path) and 'best' not in old_model_path:
                logger.log(f"removing old checkpoint: {old_model_path}")
                bf.remove(old_model_path)
            if bf.exists(old_opt_path) and 'best' not in old_opt_path:
                bf.remove(old_opt_path)


def compute_norms(params):
    grad_norm = 0.0
    param_norm = 0.0
    for p in params:
        with torch.no_grad():
            param_norm += torch.norm(p, p=2, dtype=torch.float32).item()**2
            if p.grad is not None:
                grad_norm += torch.norm(p.grad, p=2,
                                        dtype=torch.float32).item()**2
    return np.sqrt(grad_norm), np.sqrt(param_norm)


def parse_resume_step_from_filename(filename):
    """
    Parse filenames of the form path/to/modelNNNNNN.pt, where NNNNNN is the
    checkpoint's number of steps.
    """
    split = filename.split("model")
    if len(split) < 2:
        return 0
    split1 = split[-1].split(".")[0]
    try:
        return int(split1)
    except ValueError:
        return 0


def get_blob_logdir():
    # You can change this to be a separate path to save checkpoints to
    # a blobstore or some external drive.
    return logger.get_dir()


def find_resume_checkpoint():
    # On your infrastructure, you may want to override this to automatically
    # discover the latest checkpoint on your blob storage, etc.
    return None


def log_loss_dict(diffusion, ts, losses):
    for key, values in losses.items():
        logger.logkv_mean(key, values.mean().item())
        # Log the quantiles (four quartiles, in particular).
        # Skip quartile logging for FlowMatching (ts is None or diffusion has no num_timesteps)
        if ts is not None and hasattr(diffusion, 'num_timesteps'):
            for sub_t, sub_loss in zip(ts.cpu().numpy(),
                                       values.detach().cpu().numpy()):
                quartile = int(4 * sub_t / diffusion.num_timesteps)
                logger.logkv_mean(f"{key}_q{quartile}", sub_loss)
