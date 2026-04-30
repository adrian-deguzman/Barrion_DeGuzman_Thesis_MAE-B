import logging
import os
import pandas as pd
from datetime import datetime

def get_logger(name="MAE-B", log_dir="logs"):
    """
    Sets up a standard Python logger that outputs to both the console and a file.
    """
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Prevent duplicate logs if instantiated multiple times
    if logger.hasHandlers():
        return logger
        
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    # Console Handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File Handler
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fh = logging.FileHandler(os.path.join(log_dir, f"experiment_{timestamp}.log"))
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger

class CSVLogger:
    """
    Utility to record hyperparameter optimization (HPO) iterations and metrics incrementally.
    """
    def __init__(self, filepath):
        self.filepath = filepath
        self.results = []
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

    def log(self, record: dict):
        """
        Appends a dictionary of metrics/HPs to the internal list and saves to CSV.
        """
        self.results.append(record)
        df = pd.DataFrame(self.results)
        df.to_csv(self.filepath, index=False)