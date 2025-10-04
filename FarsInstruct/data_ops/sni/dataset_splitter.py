import os
import requests
import zipfile
import shutil
import json
import warnings
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Generator
from torch.utils.data import Dataset as DS
from datasets import Dataset, DatasetDict
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import copy

CACHE_DIR = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/data/sni_data"

class SNIDatasetHandler:
    def __init__(self, lang: str, cache_dir: str = CACHE_DIR, **kwargs):
        self.tasks_dir = None
        self.cache_dir: str = cache_dir
        self.task_files = []  # Just store filenames
        
        self.test_path = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/data/sni_data/splits/test"
        self.train_path = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/data/sni_data/splits/train"
        
        
    def download_data(self, force_download: bool = False):
        # handle cache dir
        os.makedirs(self.cache_dir, exist_ok=True)
        dataset_path = os.path.join(self.cache_dir, "natural-instructions")

        if os.path.exists(dataset_path) and not force_download:
            print(f"Dataset already exists at {dataset_path}")
            self.tasks_dir = os.path.join(dataset_path, "tasks")
            self._load_all_tasks()
            return

        print("Downloading sni data...")
        zip_path = os.path.join(self.cache_dir, "natural-instructions.zip")

        # download repository as a zip file
        url = "https://github.com/allenai/natural-instructions/archive/refs/heads/master.zip"
        response = requests.get(url, stream=True)
        response.raise_for_status()

        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192): 
                f.write(chunk)

        # extract zip file
        print("Extracting zip file...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.cache_dir)

        # rename the extracted folder
        extracted_folder = os.path.join(self.cache_dir, "natural-instructions-master")
        if os.path.exists(dataset_path):
            shutil.rmtree(dataset_path)
        os.rename(extracted_folder, dataset_path)

        # clean up zip file
        os.remove(zip_path)

        self.tasks_dir = os.path.join(dataset_path, "tasks")
        self._load_all_tasks()
        print(f"Downloaded dataset to {dataset_path}")

        
    def _load_all_tasks(self):
        """Load task JSON files into memory."""
        if not self.tasks_dir or not os.path.exists(self.tasks_dir):
            raise ValueError("Tasks directory not found. Please download the dataset first.")

        print("Getting task file list...")
        self.task_files = [f for f in os.listdir(self.tasks_dir) if f.endswith('.json')]
        print(f"Found {len(self.task_files)} task files")

        
    def _load_single_task(self, task_file: str) -> Dict:
        """Load a single task file on demand."""
        task_path = os.path.join(self.tasks_dir, task_file)
        try:
            with open(task_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading {task_file}: {e}")
            return {}
    
    
    def split_dataset(self, language: str):
        print(f"Discovering tasks for language: {language}...")
        
        for task_file in tqdm(self.task_files, desc="Scanning tasks"):
            # Load task data on demand
            task_data = self._load_single_task(task_file)
            if not task_data:
                continue
                
            train_data = copy.deepcopy(task_data)
            test_data = copy.deepcopy(task_data)
                
            # Check if language is supported
            input_langs = task_data.get('Input_language', [])
            output_langs = task_data.get('Output_language', [])

            if isinstance(input_langs, str):
                input_langs = [input_langs]
            if isinstance(output_langs, str):
                output_langs = [output_langs]

            cond1 = (language == "English") and ((language in input_langs) and (language in output_langs))
            cond2 = (language != "English") and ((language in input_langs) or (language in output_langs))
            if cond1 or cond2:
                instances = task_data.get('Instances', {})
                
                train, test = train_test_split(instances, test_size=0.2, random_state=42)
                
                train_data["Instances"] = train
                test_data["Instances"] = test
                
               
                task_path = os.path.join(self.tasks_dir, task_file)
                
                with open(Path(self.train_path) / task_file, "w", encoding="utf-8") as f:
                    json.dump(train_data, f, ensure_ascii=False, indent=3)

                with open(Path(self.test_path) / task_file, "w", encoding="utf-8") as f:
                    json.dump(test_data, f, ensure_ascii=False, indent=3)

    

if __name__ == "__main__":
    LANG = "English"
    sni_builder = SNIDatasetHandler(lang=LANG, cache_dir=CACHE_DIR)
    sni_builder.download_data()
    ds = sni_builder.split_dataset(LANG)
        

    