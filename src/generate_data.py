import numpy as np
import pandas as pd

def load_data(path="code/customer_engagement_companies.csv"):
    return pd.read_csv(path)
