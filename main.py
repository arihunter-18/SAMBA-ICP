# -*- coding: utf-8 -*-
"""
Main training script for SAMBA stock price forecasting model
"""

import os
import torch
import torch.nn as nn
import numpy as np
from paper_config import get_paper_config, get_dataset_info
from models import SAMBA
from utils import (
    prepare_data, init_seed, print_model_parameters, 
    pearson_correlation, rank_information_coefficient, All_Metrics
)
from trainer import Trainer


def masked_mae_loss(scaler, mask_value):
    """Masked MAE loss function"""
    def loss(preds, labels):
        if scaler:
            preds = scaler.inverse_transform(preds)
            labels = scaler.inverse_transform(labels)
        from utils.metrics import MAE_torch
        mae = MAE_torch(pred=preds, true=labels, mask_value=mask_value)
        return mae
    return loss


def main():
    """Main training function using paper configuration"""
    # Get paper configuration
    model_args, config = get_paper_config()
    dataset_info = get_dataset_info()
    
    print("🚀 SAMBA: A Graph-Mamba Approach for Stock Price Prediction")
    print(f"📚 Paper: {dataset_info['paper_title']}")
    print(f"🏛️  Conference: {dataset_info['conference']}")
    print(f"👥 Authors: {', '.join(dataset_info['authors'])}")
    print(f"📊 Expected Features: {dataset_info['total_features']}")
    print("=" * 70)
    
    # Initialize seed for reproducibility
    init_seed(config.seed)
    
    # Prepare data
    print("Loading and preparing data...")
    
    # Available datasets from the paper
    available_datasets = [ds['file'] for ds in dataset_info['datasets']]
    
    # Use IXIC (NASDAQ) as default, but you can change this
    dataset_file = 'Dataset/combined_dataframe_IXIC.csv'
    
    # Check if Dataset folder exists
    if not os.path.exists('Dataset'):
        print("❌ Dataset folder not found!")
        print("Please create a 'Dataset' folder and put your CSV files in it.")
        print("Expected files:")
        for ds in available_datasets:
            print(f"  - Dataset/{ds}")
        return
    
    # Check if dataset exists
    if not os.path.exists(dataset_file):
        print(f"❌ Dataset {dataset_file} not found!")
        print("Available datasets in Dataset folder:")
        for ds in available_datasets:
            full_path = f"Dataset/{ds}"
            if os.path.exists(full_path):
                print(f"  ✅ {full_path}")
            else:
                print(f"  ❌ {full_path}")
        return
    
    # Enable ICP for this single-file run
    config.use_icp = True
    train_loader, val_loader, test_loader, mmn, num_features = prepare_data(
        csv_file=dataset_file,
        window=config.lag,
        predict=config.horizon,
        test_ratio=config.test_ratio,
        val_ratio=config.val_ratio,
        use_icp=config.use_icp,
        icp_alpha=config.icp_alpha,
        icp_bins=config.icp_env_bins,
        icp_lookback=config.icp_lookback,
        icp_min_features=config.icp_min_features,
        aggregate_all=False
    )
    
    # Update config with actual number of features (nodes in the graph)
    config.num_nodes = num_features
    print(f"Number of features (graph nodes): {num_features}")
    
    # Convert config to dict for compatibility
    args = config.to_dict()
    # Auto-select device
    args['device'] = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    # Initialize model with paper configuration
    print("Initializing SAMBA model...")
    model_args.vocab_size = num_features  # Update with actual number of features
    
    model = SAMBA(
        model_args,
        args.get('hid'),
        args.get('lag'),
        args.get('horizon'),
        args.get('embed_dim'),
        args.get("cheb_k")
    )
    
    model = model.to(args.get('device'))
    
    # Initialize model parameters
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)
    
    print_model_parameters(model, only_num=False)
    
    # Setup loss function
    if args.get('loss_func') == 'mask_mae':
        loss = masked_mae_loss(mmn, mask_value=0.0)
    elif args.get('loss_func') == 'mae':
        loss = torch.nn.L1Loss().to(args.get('device'))
    elif args.get('loss_func') == 'mse':
        loss = torch.nn.MSELoss().to(args.get('device'))
    else:
        raise ValueError(f"Unknown loss function: {args.get('loss_func')}")
    
    # Setup optimizer
    optimizer = torch.optim.Adam(
        params=model.parameters(), 
        lr=args.get('lr_init'), 
        eps=1.0e-8,
        weight_decay=0, 
        amsgrad=False
    )
    
    # Setup learning rate scheduler
    lr_scheduler = None
    if args.get('lr_decay'):
        print('Applying learning rate decay.')
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer=optimizer,
            milestones=[
                int(0.5 * args.get('epochs')),
                int(0.7 * args.get('epochs')),
                int(0.9 * args.get('epochs')),
            ],
            gamma=0.1
        )
    
    # Initialize trainer
    trainer = Trainer(
        model, loss, optimizer, train_loader, val_loader, test_loader, 
        args=args, lr_scheduler=lr_scheduler
    )
    
    # Start training
    print("Starting training...")
    y_pred, y_true = trainer.train()
    
    # Evaluate on test set
    print("Evaluating on test set...")
    y1, y2 = trainer.test(trainer.model, trainer.args, test_loader, trainer.logger)
    
    # Convert predictions and targets (already in return space)
    y_p = y1.squeeze(-1).detach().cpu()
    y_t = y2.squeeze(-1).detach().cpu()

    # Calculate metrics directly on returns
    mae, rmse, _ = All_Metrics(y_p, y_t, None, None)
    IC = pearson_correlation(y_t, y_p)
    RIC = rank_information_coefficient(y_t.view(-1), y_p.view(-1))
    
    print(f"Final Results:")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Information Coefficient (IC): {IC:.4f}")
    print(f"Rank Information Coefficient (RIC): {RIC:.4f}")
    
    # Save results
    result_train_file = os.path.join("SAMBA_Model", "results")
    os.makedirs(result_train_file, exist_ok=True)
    
    with open('samba_results.txt', 'a') as f:
        f.write(f"IC: {np.array(IC)}\n")
        f.write(f"RIC: {np.array(RIC)}\n")
        f.write(f"MAE: {np.array(mae)}\n")
        f.write(f"RMSE: {np.array(rmse)}\n\n")
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
