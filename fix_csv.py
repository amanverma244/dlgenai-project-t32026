import pandas as pd

def fix_submission():
    try:
        
        df_preds = pd.read_csv("submission17.csv")
        
        
        df_template = pd.read_csv("data/sample_submission.csv")
        
        
        merged = pd.merge(df_template[['ID', 'image_id', 'defect_type']], 
                          df_preds, 
                          on=['image_id', 'defect_type'], 
                          how='left')
        
        
        merged['mask_rle'] = merged['mask_rle'].fillna(" ")
        
        
        merged[['ID', 'image_id', 'defect_type', 'mask_rle']].to_csv("KAGGLE_UPLOAD_ME17.csv", index=False)
        print("Success! Generated safely merged KAGGLE_UPLOAD_ME17.csv")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    fix_submission()