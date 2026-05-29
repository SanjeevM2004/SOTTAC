import json
import os

filepath = 'results/pickles/Humanoid_sottac_benchmark.json'

# Change this to whichever method you want to erase and re-run (e.g. 'Natural GA', 'GN2')
key_to_remove = 'Policy Hessian'

if os.path.exists(filepath):
    with open(filepath, 'r') as f:
        data = json.load(f)
        
    original_methods = set(d["Method"] for d in data if "Method" in d)
    print(f"Original Methods saved in JSON: {original_methods}")
    
    if key_to_remove in original_methods:
        print(f"Erasing all data for '{key_to_remove}'...")
        
        # Keep only the rows that DO NOT match the key
        filtered_data = [d for d in data if d.get("Method") != key_to_remove]
        
        with open(filepath, 'w') as f:
            json.dump(filtered_data, f, indent=4)
            
        final_methods = set(d["Method"] for d in filtered_data if "Method" in d)
        print(f"Final Methods remaining: {final_methods}")
        print(f"\nSuccess! Next time you run `python benchmark.py`, '{key_to_remove}' will start completely fresh!")
    else:
        print(f"'{key_to_remove}' not found in the file.")
else:
    print(f"Error: {filepath} not found.")
