import os
import pandas as pd
import requests

def download_data():
    raw_data_dir = os.path.join("data", "raw")
    os.makedirs(raw_data_dir, exist_ok=True)
    
    url = "https://raw.githubusercontent.com/amankharwal/Website-data/master/marketing_campaign.csv"
    output_path = os.path.join(raw_data_dir, "marketing_campaign.csv")
    
    print(f"Downloading dataset from: {url}")
    try:
        # Use requests to download the file
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        with open(output_path, "wb") as f:
            f.write(response.content)
        print(f"Dataset successfully downloaded and saved to: {output_path}")
        return output_path
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise

def validate_data(file_path):
    print("\nValidating dataset integrity...")
    try:
        # The dataset is semi-colon separated
        df = pd.read_csv(file_path, sep=";")
        
        # Check basic properties
        rows, cols = df.shape
        print(f"Dataset shape: {rows} rows, {cols} columns")
        
        # Assert minimum size
        assert rows > 0, "Dataset is empty!"
        assert cols > 1, "Dataset should have multiple columns. Check separator!"
        
        # Check if expected columns exist
        required_cols = ["ID", "Year_Birth", "Education", "Marital_Status", "Income"]
        for col in required_cols:
            assert col in df.columns, f"Required column '{col}' is missing!"
            
        print("Integrity check PASSED: Columns verified, valid row counts.")
        print("\nDataset Columns Preview:")
        print(df.columns.tolist())
        
        # Generate summary stats
        print("\nDataset Summary Stats:")
        print(df.describe(include="all").head(5))
        
        return df
    except Exception as e:
        print(f"Integrity check FAILED: {e}")
        raise

if __name__ == "__main__":
    path = download_data()
    validate_data(path)
