import json
import warnings
from typing import List, Optional
from transformers import AutoTokenizer
from datasets import load_dataset, concatenate_datasets
import logging
logging.basicConfig(level=logging.INFO)

from FarsInstruct.data_ops.prompter import Prompter
from .buffer_manager import MEMORY_BUFFER

class GlobalMMLU:
    def __init__(self, tokenizer: AutoTokenizer, max_len: int, language: str, lang_code: str, model_family: str, ds_path: str, 
                             split: str, prompt_format: str = "multi_choice", categories: Optional[List[str]] = None, 
                             use_buffer: bool = True, **kwargs):
        
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.ds_path = ds_path
        self.lang_code = lang_code
        self.lang = language
        self.prompt_format = prompt_format
        self.ds = load_dataset(self.ds_path, self.lang_code)[split]
        self.seed = kwargs["seed"]
        self.use_buffer = use_buffer
        self.split = split
        
        try:
            self.buffer_size = MEMORY_BUFFER[self.lang]
        except Exception as e:
            warnings.warn(f"{e}")
            
        self.prompter = Prompter(model_family)
        
        self.ds = self.filter_dataset_by_category(categories, self.ds)
        
        print(f"Global MMLU Number of unique categories: {self.ds.unique('subject_category')}")
        for cat in categories:
            new_ds = self.ds.filter(lambda exp: exp["subject_category"] == cat)
            print(f"Dataset length of the category {cat}: {len(new_ds)}")
        
        
    def filter_dataset_by_category(self, categories, ds):
        ds_list = []
        for cat in categories:
            new_ds = ds.filter(lambda exp: exp["subject_category"] == cat)
            if self.split == "dev":
                new_ds = new_ds.select(range(0, min(100, len(new_ds))))
            else:
                new_ds = new_ds.shuffle(seed=self.seed).select(range(0, min(self.buffer_size[cat], len(new_ds))))
            ds_list.append(new_ds)
                
        return concatenate_datasets(ds_list)
        
        
    def get_tokenized_data(self, in_torch_format: bool, for_eval: bool = False):
        if for_eval:
            self.tokenized_ds = self.ds.map(self.eval_tokenize_fn, batched=True, desc="tokenizing data...") 
            if in_torch_format:
                return self.tokenized_ds.with_format("torch")
            else:
                return self.tokenized_ds
            
        else:
            self.tokenized_ds = self.ds.map(self.tokenize_fn, batched=True, desc="tokenizing data...")
            if in_torch_format:
                return self.tokenized_ds.with_format("torch", columns=["input_ids", "attention_mask"])
            else:
                return self.tokenized_ds        
        
    def tokenize_fn(self, examples):
        formatted_exp = []
        inputs = examples["question"]
        outputs = examples["answer"]
        option_a = examples["option_a"]
        option_b = examples["option_b"]
        option_c = examples["option_c"]
        option_d = examples["option_d"]
                
        for i , o, p1, p2, p3, p4 in zip(inputs, outputs, option_a, option_b, option_c, option_d):
            input_ = self.prompter.render(i, op1=p1, op2=p2, op3=p3, op4=p4, prompt_format=self.prompt_format)
            output_ = o
            full_prompt = input_ + output_ + self.tokenizer.eos_token
            formatted_exp.append(full_prompt)
                         
        tokenized = self.tokenizer(
            formatted_exp,
            padding="max_length", 
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
            add_special_tokens=False
        )   
        
        del formatted_exp
        
        return tokenized     
    
    
    def eval_tokenize_fn(self, examples):
        formatted_exp = []
        inputs = examples["question"]
        option_a = examples["option_a"]
        option_b = examples["option_b"]
        option_c = examples["option_c"]
        option_d = examples["option_d"]
                
        for i , p1, p2, p3, p4 in zip(inputs, option_a, option_b, option_c, option_d):
            input_ = self.prompter.render(i, op1=p1, op2=p2, op3=p3, op4=p4, prompt_format=self.prompt_format)
            formatted_exp.append(input_)
                         
        tokenized = self.tokenizer(
            formatted_exp,
            padding="max_length", 
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
            add_special_tokens=False
        )   
        
        del formatted_exp
        
        return tokenized
        
    
    
