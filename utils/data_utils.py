# -*- coding: utf-8 -*-
"""
Data loading and preprocessing utilities
"""

import torch
import torch.utils.data
import pandas as pd
import numpy as np
import os
from glob import glob
from typing import Tuple, List, Dict
from .causal_icp import compute_environments, icp_select_features


class MinMaxNorm01:
    """Scale data to range [0, 1]"""
    
    def __init__(self):
        pass
    
    def fit(self, x):
        self.min = x.min()
        self.max = x.max()
    
    def transform(self, x):
        x = 1.0 * (x - self.min) / (self.max - self.min)
        return x
    
    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)
    
    def inverse_transform(self, x):
        x = x * (self.max - self.min) + self.min
        return x


def data_loader(X, Y, batch_size, shuffle=True, drop_last=True):
    """Create PyTorch DataLoader from tensors"""
    cuda = True if torch.cuda.is_available() else False
    TensorFloat = torch.cuda.FloatTensor if cuda else torch.FloatTensor
    X, Y = TensorFloat(X), TensorFloat(Y)
    data = torch.utils.data.TensorDataset(X, Y)
    dataloader = torch.utils.data.DataLoader(
        data, 
        batch_size=batch_size,
        shuffle=shuffle, 
        drop_last=drop_last
    )
    return dataloader


def _load_single_file_data(csv_file: str) -> Tuple[np.ndarray, np.ndarray, pd.Series]:
    """Load a single combined_dataframe CSV and return (features, targets, dates).
    
    Returns:
        features: (T, F) array of feature values
        targets: (T,) array of next-day returns
        dates: pd.Series of dates aligned with features
    """
    df = pd.read_csv(csv_file, index_col=None)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Identify feature columns (exclude Date, Name, Price, Vol.)
    exclude_cols = ['Date', 'Name', 'Price', 'Vol.']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    # Extract features
    X = df[feature_cols].values.astype(np.float32)
    
    # Compute target: next-day return
    y = df['Price'].pct_change().shift(-1).values.astype(np.float32)
    
    # Drop last row (no target available) and first row (NaN return from pct_change)
    valid_idx = ~(np.isnan(y) | np.isnan(X).any(axis=1))
    X = X[valid_idx]
    y = y[valid_idx]
    dates = df.loc[valid_idx, 'Date'].reset_index(drop=True)
    
    return X, y, dates


def prepare_data(csv_file=None, window=5, predict=1, test_ratio=0.15, val_ratio=0.05,
                 use_icp: bool = False, icp_alpha: float = 0.05, icp_bins: int = 3,
                 icp_lookback: int = 21, icp_min_features: int = 20,
                 aggregate_all: bool = False):
    """
    Prepare data for training from CSV file(s)
    
    Args:
        csv_file: Path to single CSV file (required if aggregate_all=False)
        window: Input sequence length
        predict: Output sequence length
        test_ratio: Ratio of data for testing
        val_ratio: Ratio of data for validation
        use_icp: Apply ICP causal feature selection
        icp_alpha: FDR threshold for ICP
        icp_bins: Number of volatility bins for environments
        icp_lookback: Rolling window for volatility
        icp_min_features: Minimum features to retain
        aggregate_all: If True, load all US+India; if False, single file only
    
    Returns:
        train_loader, val_loader, test_loader, mmn, num_features
    """
    if not aggregate_all:
        # Single-file mode: load IXIC, NYSE, or DJI directly
        if csv_file is None or not os.path.exists(csv_file):
            raise ValueError('Single-file mode requires a valid csv_file path')
        
        X_full, y_full, dates = _load_single_file_data(csv_file)
        
        # Build temporal sequences
        T = len(y_full)
        X_seq = []
        Y_seq = []
        for i in range(T - window):
            X_seq.append(X_full[i:i + window, :])
            Y_seq.append(y_full[i + window])
        
        X_seq = np.stack(X_seq, axis=0)  # (B, window, F)
        Y_seq = np.array(Y_seq)[:, None, None]  # (B, 1, 1)
        
        # Time-based split (oldest = test, middle = train, newest = val)
        total = X_seq.shape[0]
        test_len = int(test_ratio * total)
        val_len = int(val_ratio * total)
        train_len = total - test_len - val_len
        
        X_test_np = X_seq[:test_len]
        Y_test_np = Y_seq[:test_len]
        X_train_np = X_seq[test_len:test_len + train_len]
        Y_train_np = Y_seq[test_len:test_len + train_len]
        X_val_np = X_seq[test_len + train_len:]
        Y_val_np = Y_seq[test_len + train_len:]
        
        # Normalize on train only
        mmn = MinMaxNorm01()
        flat_train = X_train_np.reshape(-1, X_train_np.shape[-1])
        mmn.fit(flat_train)
        X_train_np = mmn.transform(X_train_np.reshape(-1, X_train_np.shape[-1])).reshape(X_train_np.shape)
        X_val_np = mmn.transform(X_val_np.reshape(-1, X_val_np.shape[-1])).reshape(X_val_np.shape)
        X_test_np = mmn.transform(X_test_np.reshape(-1, X_test_np.shape[-1])).reshape(X_test_np.shape)
        
        # ICP feature selection on train
        selected_idx = list(range(X_train_np.shape[-1]))
        if use_icp:
            # Build environments over full returns and align to training sequence endpoints
            returns_full = pd.Series(y_full, index=dates)
            env_full = compute_environments(returns_full, lookback=icp_lookback, n_bins=icp_bins)

            # Sequence endpoints for training windows (end at i+window-1)
            seq_end_idx = np.arange(test_len + window - 1, test_len + train_len + window - 1)
            env_train = env_full.iloc[seq_end_idx]
            valid_mask = ~env_train.isna()

            # Filter training samples without valid env labels (due to lookback)
            X_train_aligned = X_train_np[valid_mask.values]
            Y_train_aligned = Y_train_np[valid_mask.values]
            env_aligned = env_train[valid_mask].reset_index(drop=True)

            icp_res = icp_select_features(
                X_train_aligned,
                Y_train_aligned.squeeze(),
                env_aligned,
                alpha=icp_alpha,
                min_features=icp_min_features
            )
            selected_idx = icp_res['selected_idx']
            print(f"ICP selected {len(selected_idx)} features from {X_train_np.shape[-1]}")
            print(f"Selected feature indices: {selected_idx[:10]}..." if len(selected_idx) > 10 else f"Selected: {selected_idx}")

            # Apply selection to all splits
            X_train_np = X_train_np[..., selected_idx]
            X_val_np = X_val_np[..., selected_idx]
            X_test_np = X_test_np[..., selected_idx]

            # Persist selections for reproducibility
            try:
                save_dir = os.path.join("logs", "icp")
                os.makedirs(save_dir, exist_ok=True)
                out_path = os.path.join(save_dir, "selected_indices.npy")
                np.save(out_path, np.array(selected_idx, dtype=np.int32))
                print(f"Saved ICP selected feature indices to {out_path}")
            except Exception:
                print("Warning: could not persist ICP selected indices")
        
        # To torch tensors
        cuda = True if torch.cuda.is_available() else False
        TensorFloat = torch.cuda.FloatTensor if cuda else torch.FloatTensor
        X_train = TensorFloat(X_train_np)
        Y_train = TensorFloat(Y_train_np)
        X_val = TensorFloat(X_val_np)
        Y_val = TensorFloat(Y_val_np)
        X_test = TensorFloat(X_test_np)
        Y_test = TensorFloat(Y_test_np)
        
        # Create data loaders
        train_loader = data_loader(X_train, Y_train, 64, shuffle=False, drop_last=False)
        val_loader = data_loader(X_val, Y_val, 64, shuffle=False, drop_last=False)
        test_loader = data_loader(X_test, Y_test, 64, shuffle=False, drop_last=False)
        
        return train_loader, val_loader, test_loader, mmn, X_train.shape[-1]
    
    else:
        raise NotImplementedError("Aggregate mode not yet supported in revised implementation")
