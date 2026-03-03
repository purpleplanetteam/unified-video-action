import json
import argparse

def create_mini_json(num_samples, output_file):
    # The datasets you are working with
    datasets = [
        "cup_arrangement_0", 
        "towel_folding_0", 
        "mouse_arrangement_0"
    ]
    
    # Create the index list based on the user input argument
    # e.g., if num_samples is 10, this creates [0, 1, ..., 9]
    mini_indices = list(range(num_samples))
    
    data = {}
    for ds in datasets:
        data[ds] = mini_indices
    
    with open(output_file, "w") as f:
        json.dump(data, f, indent=4)
    
    print(f"✅ Generated {output_file} with {num_samples} samples.")
    print("Content Preview:")
    print(json.dumps(data, indent=4))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a JSON file with dataset indices.")
    
    # Argument for number of samples (default is 5)
    parser.add_argument(
        "-n", "--num_samples", 
        type=int, 
        default=5, 
        help="Number of samples to include (default: 5)"
    )
    
    # Optional argument for output filename
    parser.add_argument(
        "-o", "--output", 
        type=str, 
        default="mini_sample.json", 
        help="Output JSON filename (default: mini_sample.json)"
    )

    args = parser.parse_args()
    
    create_mini_json(args.num_samples, args.output)