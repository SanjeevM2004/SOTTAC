import pickle
import os

filepath = 'results/pickles/model_performance_sottac.pkl'

if os.path.exists(filepath):
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    print(f"Original keys in pickle file: {list(data.keys())}")
    
    key_to_remove = 'Natural GA'
    if key_to_remove in data:
        print(f"Erasing '{key_to_remove}'...")
        del data[key_to_remove]
    else:
        print(f"'{key_to_remove}' not found in the file.")
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
        
    print(f"Final keys saved to pickle file: {list(data.keys())}")
else:
    print(f"Error: {filepath} not found.")
