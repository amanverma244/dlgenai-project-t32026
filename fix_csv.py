import pandas as pd

def fix_submission():
    try:
        
        df_preds = pd.read_csv("submission4.csv")
        
        
        df_template = pd.read_csv("data/sample_submission.csv")
        
        
        df_template["mask_rle"] = df_preds["EncodedPixels"].fillna(" ")
        
        
        df_template.to_csv("KAGGLE_UPLOAD_ME4.csv", index=False)
        print("Success! Generated KAGGLE_UPLOAD4.csv")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    fix_submission()