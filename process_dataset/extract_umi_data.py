import os
import subprocess
import multiprocessing as mp
import click
import tempfile
import shutil
from collections import defaultdict
from tqdm import tqdm

def list_tar_contents(tar_lz4_path):
    """
    Returns list of files inside tar archive.
    """
    cmd = f"lz4 -d -c {tar_lz4_path} | tar tf -"
    result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]

def sample_files_per_folder(files, max_files, dataset_name):
    """
    Robust Zarr sampler:
    1. Finds folders containing .zarray (these are the data arrays).
    2. Collects all chunks belonging to those arrays.
    3. Keeps all metadata (.zgroup, .zattrs, etc).
    """
    files = [f for f in files if not f.endswith("/")]
    
    array_folders = set()
    for f in files:
        if f.endswith('.zarray'):
            array_folders.add(os.path.dirname(f))
    
    sampled_files = []
    folder_chunks = defaultdict(list)
    
    for f in files:
        dirname = os.path.dirname(f)
        basename = os.path.basename(f)
        
        if basename in ['.zgroup', '.zarray', '.zattrs', '.zmetadata']:
            sampled_files.append(f)
            continue
        
        if dirname in array_folders:
            folder_chunks[dirname].append(f)
        else:
            pass

    # 3. Sampling logic with Logging
    stats_msg = []
    for folder, chunks in folder_chunks.items():
        chunks.sort() # Ensure we take the start of the sequence (0, 1, 2...)
        
        total_chunks = len(chunks)
        keep_count = min(total_chunks, max_files)
        
        # Select the files
        sampled_files.extend(chunks[:keep_count])
        
        # Clean folder name for display
        short_name = folder.split("/")[-1]
        stats_msg.append(f"{short_name}: {keep_count}/{total_chunks}")

    print(f"  [{dataset_name}] Captured: " + ", ".join(stats_msg[:5]) + " ...")

    return sampled_files

def extract_data(dataset_name: str, data_dir: str, output_dir: str, files_per_folder: int, overwrite: bool):
    out_path = f"{output_dir}/{dataset_name}.zarr"
    
    # --- Overwrite Logic ---
    if os.path.exists(out_path):
        if overwrite:
            try:
                shutil.rmtree(out_path)
            except OSError as e:
                print(f"Error removing {out_path}: {e}")
        else:
            print(f"Skipping {dataset_name} (exists)")
            return 0

    archive = f"{data_dir}/{dataset_name}.zarr.tar.lz4"
    if not os.path.exists(archive):
        # Try checking for zip just in case, though this script uses lz4 command
        if os.path.exists(f"{data_dir}/{dataset_name}.zarr.zip"):
            print(f"ERROR: Found .zip for {dataset_name} but script expects .tar.lz4")
        else:
            print(f"Warning: Archive {archive} not found.")
        return 0

    files = list_tar_contents(archive)
    sampled_files = sample_files_per_folder(files, files_per_folder, dataset_name)

    os.makedirs(out_path, exist_ok=True)

    with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
        for file in sampled_files:
            f.write(file + "\n")
        file_list_path = f.name

    # Extract only the listed files
    cmd = (
        f"lz4 -d -c {archive} | "
        f"tar xf - -C {output_dir} --files-from={file_list_path}"
    )

    try:
        subprocess.run(cmd, shell=True, check=True, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        print(f"Error extracting {dataset_name}: {e}")
    finally:
        os.remove(file_list_path)

    return len(sampled_files)

def extract_data_wrapper(args):
    return extract_data(*args)

@click.command()
@click.argument("datasets", type=str, required=True)
@click.option("--data_dir", type=str, default="data/umi_multitask/lz4")
@click.option("--output_dir", type=str, default="data/umi_multitask/zarr")
@click.option(
    "--count",
    type=int,
    default=50,
    help="Number of files to extract per folder (default: 50).",
)
@click.option(
    "--overwrite",
    is_flag=True,
    help="Force overwrite if dataset already exists.",
)
def main(datasets: str, data_dir: str, output_dir: str, count: int, overwrite: bool):
    datasets_list = datasets.split(",")

    num_processes = min(mp.cpu_count(), len(datasets_list))
    args = [(d, data_dir, output_dir, count, overwrite) for d in datasets_list]

    print(f"Starting extraction of {len(datasets_list)} datasets...")
    
    # Using map instead of imap_unordered to keep debug prints somewhat ordered per process start
    with mp.Pool(num_processes) as pool:
        for _ in tqdm(
            pool.imap_unordered(extract_data_wrapper, args),
            total=len(args),
            desc="Processing",
        ):
            pass

if __name__ == "__main__":
    main()