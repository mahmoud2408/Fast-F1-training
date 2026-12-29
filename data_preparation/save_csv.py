import os
# Save a DataFrame as a CSV in the data directory.
def write_csv(df, filename, output_dir='data'):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    df.to_csv(path, index=False)
    print(f"✅ {filename} saved to {path}")
