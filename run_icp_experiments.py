# -*- coding: utf-8 -*-
"""
Comprehensive ICP experiments: Baseline vs ICP-enhanced SAMBA
Runs on IXIC, NYSE, and DJI datasets with systematic A/B comparison
"""

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import time
from paper_config import get_paper_config
from models import SAMBA
from utils import (
    prepare_data, init_seed, print_model_parameters,
    pearson_correlation, rank_information_coefficient, All_Metrics
)
from trainer import Trainer


def run_single_experiment(dataset_file, use_icp=False, config=None, model_args=None):
    """Run one training experiment on a dataset"""
    
    dataset_name = os.path.splitext(os.path.basename(dataset_file))[0]
    print(f"\n{'='*70}")
    print(f"Dataset: {dataset_name}")
    print(f"ICP Enabled: {use_icp}")
    print(f"{'='*70}\n")
    
    # Prepare data
    train_loader, val_loader, test_loader, mmn, num_features = prepare_data(
        csv_file=dataset_file,
        window=config.lag,
        predict=config.horizon,
        test_ratio=config.test_ratio,
        val_ratio=config.val_ratio,
        use_icp=use_icp,
        icp_alpha=config.icp_alpha,
        icp_bins=config.icp_env_bins,
        icp_lookback=config.icp_lookback,
        icp_min_features=config.icp_min_features,
        aggregate_all=False
    )
    
    print(f"Number of features (post-ICP): {num_features}")
    
    # Initialize model
    import copy
    model_args_copy = copy.deepcopy(model_args)
    model_args_copy.vocab_size = num_features
    
    args = config.to_dict()
    args['device'] = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    args['log_dir'] = f"./logs/{dataset_name}_{'icp' if use_icp else 'baseline'}"
    os.makedirs(args['log_dir'], exist_ok=True)
    
    model = SAMBA(
        model_args_copy,
        args.get('hid'),
        args.get('lag'),
        args.get('horizon'),
        args.get('embed_dim'),
        args.get("cheb_k")
    )
    
    model = model.to(args.get('device'))
    
    # Initialize weights
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)
    
    print_model_parameters(model, only_num=False)
    
    # Loss and optimizer
    loss = torch.nn.L1Loss().to(args.get('device'))
    optimizer = torch.optim.Adam(params=model.parameters(), lr=args.get('lr_init'), 
                                 eps=1.0e-8, weight_decay=0, amsgrad=False)
    
    # Learning rate scheduler
    lr_scheduler = None
    if args.get('lr_decay'):
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer=optimizer,
            milestones=[
                int(0.5 * args.get('epochs')),
                int(0.7 * args.get('epochs')),
                int(0.9 * args.get('epochs')),
            ],
            gamma=0.1
        )
    
    # Train
    trainer = Trainer(
        model, loss, optimizer, train_loader, val_loader, test_loader,
        args=args, lr_scheduler=lr_scheduler
    )
    
    start_time = time.time()
    y_pred, y_true = trainer.train()
    training_time = time.time() - start_time
    
    # Evaluate
    y1, y2 = trainer.test(trainer.model, trainer.args, test_loader, trainer.logger)
    
    # Calculate metrics
    y_p = y1.squeeze(-1).detach().cpu()
    y_t = y2.squeeze(-1).detach().cpu()
    
    mae, rmse, _ = All_Metrics(y_p, y_t, None, None)
    IC = pearson_correlation(y_t, y_p)
    RIC = rank_information_coefficient(y_t.view(-1), y_p.view(-1))
    
    results = {
        'dataset': dataset_name,
        'icp_enabled': use_icp,
        'num_features': num_features,
        'mae': float(mae),
        'rmse': float(rmse),
        'ic': float(IC),
        'ric': float(RIC),
        'training_time_min': training_time / 60
    }
    
    print(f"\nResults for {dataset_name} ({'ICP-Enhanced' if use_icp else 'Baseline'}):")
    print(f"  Features: {num_features}")
    print(f"  MAE: {mae:.6f}")
    print(f"  RMSE: {rmse:.6f} (lower is better)")
    print(f"  IC (Pearson): {IC:.6f} (higher is better)")
    print(f"  RIC (Spearman): {RIC:.6f} (higher is better)")
    print(f"  Training Time: {training_time/60:.2f} min")
    
    return results


def main():
    """Run comprehensive experiments across datasets and configurations"""
    
    print("="*70)
    print("ICP-Enhanced SAMBA: Causal Feature Selection Evaluation")
    print("Systematic A/B Testing: Baseline vs Invariant Causal Prediction")
    print("="*70)
    
    # Get base config
    model_args, config = get_paper_config()
    
    # Initialize seed
    init_seed(config.seed)
    
    # Datasets to evaluate
    datasets = [
        'Dataset/combined_dataframe_IXIC.csv',
        'Dataset/combined_dataframe_NYSE.csv',
        'Dataset/combined_dataframe_DJI.csv'
    ]
    
    # Check availability
    available_datasets = [d for d in datasets if os.path.exists(d)]
    if not available_datasets:
        print("ERROR: No datasets found!")
        return
    
    print(f"\nFound {len(available_datasets)} datasets:")
    for d in available_datasets:
        print(f"  - {d}")
    
    # Run experiments
    all_results = []
    
    for dataset_file in available_datasets:
        # Baseline (no ICP)
        config.use_icp = False
        baseline_results = run_single_experiment(dataset_file, use_icp=False, 
                                                 config=config, model_args=model_args)
        all_results.append(baseline_results)
        
        # ICP-enhanced
        config.use_icp = True
        icp_results = run_single_experiment(dataset_file, use_icp=True,
                                           config=config, model_args=model_args)
        all_results.append(icp_results)
    
    # Save summary
    results_df = pd.DataFrame(all_results)
    results_df.to_csv('icp_experiment_results.csv', index=False)
    
    print("\n" + "="*70)
    print("SUMMARY: All Experiments")
    print("="*70)
    print(results_df.to_string(index=False))
    
    # Compute relative performance changes
    print("\n" + "="*70)
    print("ICP-Enhanced vs Baseline: Relative Performance Changes")
    print("="*70)
    
    for dataset_name in results_df['dataset'].unique():
        baseline = results_df[(results_df['dataset'] == dataset_name) & 
                             (results_df['icp_enabled'] == False)].iloc[0]
        icp = results_df[(results_df['dataset'] == dataset_name) & 
                        (results_df['icp_enabled'] == True)].iloc[0]
        
        rmse_change = ((baseline['rmse'] - icp['rmse']) / baseline['rmse']) * 100
        ic_change = ((icp['ic'] - baseline['ic']) / abs(baseline['ic'])) * 100
        ric_change = ((icp['ric'] - baseline['ric']) / abs(baseline['ric'])) * 100
        
        print(f"\n{dataset_name}:")
        print(f"  RMSE: {rmse_change:+.2f}% (positive = reduction, better)")
        print(f"  IC:   {ic_change:+.2f}% (positive = improvement, better)")
        print(f"  RIC:  {ric_change:+.2f}% (positive = improvement, better)")
        print(f"  Dimensionality: {baseline['num_features']} → {icp['num_features']} features ({100*(1-icp['num_features']/baseline['num_features']):.1f}% reduction)")
    
    print("\n✅ All experiments completed! Results saved to icp_experiment_results.csv")


if __name__ == "__main__":
    main()

