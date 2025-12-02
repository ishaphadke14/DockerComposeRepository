#!/usr/bin/env python3
import os
import sys
import pickle
import pandas as pd
import numpy as np
# 🧠 NEW IMPORT: PyBrain Data Structure
from pybrain.datasets import SupervisedDataSet 

print("=" * 60)
print("AI Model Activation Application - UE_07_App5.py")
print("=" * 60)

# Get paths from environment variables or use defaults
model_path = os.environ.get('MODEL_PATH', './currentSolution.pickle')
activation_path = os.environ.get('ACTIVATION_PATH', './activation_data.csv')

try:
    # Step 1: Load the AI Model
    print(f"\n[STEP 1] Loading AI Model from: {model_path}")
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"✓ Model loaded successfully")
        print(f"    Model type: {type(model)}")
    else:
        print(f"✗ Model file not found at {model_path}")
        sys.exit(1)
    
    # --- START OF STEP 2: DATA LOADING AND CLEANING FIX ---
    # Step 2: Load and Clean Activation Data
    print(f"\n[STEP 2] Loading and Cleaning Activation Data from: {activation_path}")
    if os.path.exists(activation_path):
        data = pd.read_csv(activation_path)
        print(f"✓ Activation data loaded successfully (Initial shape: {data.shape})")

        # 🐛 FIX: Robust data cleaning to handle non-numeric values like 'badValuesStartFromHere'
        
        # 1. Force the 'x' and 'y' columns to numeric, setting errors (like strings) to NaN
        initial_length = len(data)
        for col in ['x', 'y']:
            data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # 2. Drop rows where 'x' or 'y' are NaN (removing the corrupted entries)
        data_cleaned = data.dropna(subset=['x', 'y']).copy()
        data = data_cleaned # Use the cleaned dataframe for subsequent steps
        
        # 3. Report cleaning results
        removed_entries = initial_length - len(data)
        print(f"✓ Data cleaned successfully")
        print(f"    Removed {removed_entries} corrupted entries.")
        
        print(f"    Data shape: {data.shape}")
        print(f"    Columns: {list(data.columns)}")
        print(f"\n  First few rows (Cleaned):")
        print(data.head())
    else:
        print(f"✗ Activation data file not found at {activation_path}")
        sys.exit(1)
    # --- END OF STEP 2: DATA LOADING AND CLEANING FIX ---

    # Step 3: Activate the Model
    print(f"\n[STEP 3] Activating Model with Data")
    print(f"✓ Processing {len(data)} data entries")
    
    # Prepare the data for prediction
    # 1. Explicitly select 'x' as the input feature, reshape to (N_samples, 1_feature)
    # The data is now guaranteed to be numeric here.
    X_values = data['x'].values.reshape(-1, 1) 
    
    print(f"    Using feature: ['x']")
    
    try:
        # 🐛 PyBrain FIX: Convert raw NumPy data into a PyBrain SupervisedDataSet.
        ds = SupervisedDataSet(1, 1) 
        
        # Add the 'x' values as input features and a dummy target column
        ds.setField('input', X_values)
        ds.setField('target', np.zeros_like(X_values)) # Dummy targets
        
        # ✅ FIX: Using len(X_values) to count samples safely
        print(f"    PyBrain DataSet created with {len(X_values)} samples.")

        # Use the dedicated activateOnDataset method for batch processing.
        predictions = model.activateOnDataset(ds) 
        print(f"✓ Predictions made successfully")
        
    except Exception as e:
        print(f"    FAILED: Could not activate model.")
        print(f"    Error details: {e}")
        sys.exit(1)
    
    # Step 4: Output Results
    print(f"\n[STEP 4] Final Results")
    print(f"=" * 60)
    print(f"✓ Model Activation Complete")
    # Ensure predictions is a simple 1D array for len() and statistics
    predictions = np.ravel(predictions)
    
    print(f"    Total entries processed: {len(predictions)}")
    print(f"\nPredictions (first 10):")
    for i, pred in enumerate(predictions[:10]):
        print(f"    Entry {i+1}: {pred}")
    
    if len(predictions) > 10:
        print(f"    ... and {len(predictions) - 10} more")
    
    print(f"\nStatistics:")
    print(f"    Mean prediction: {np.mean(predictions):.4f}")
    print(f"    Std prediction: {np.std(predictions):.4f}")
    print(f"    Min prediction: {np.min(predictions):.4f}")
    print(f"    Max prediction: {np.max(predictions):.4f}")
    print(f"=" * 60)
    print(f"✓ Application completed successfully")
    
except Exception as e:
    print(f"\n✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)