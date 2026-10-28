import json
import warnings
from typing import List, Optional
from transformers import AutoTokenizer
from datasets import load_dataset, concatenate_datasets
import logging
logging.basicConfig(level=logging.INFO)

from FarsInstruct.data_ops.prompter import Prompter
from .buffer_manager import MEMORY_BUFFER

glue_qa_templates = {
    "cola": (
        "Definition: Determine if the given sentence is grammatically acceptable.\n\n"
        "Input: \n{sentence}\n"
        "Output:"
    ),

    "sst2": (
        "Definition: Identify the sentiment (positive or negative) of the following sentence.\n\n"
        "Input: {sentence}\n"
        "Output:"
    ),

    "mrpc": (
        "Definition: Determine whether the two sentences have the same meaning.\n\n"
        "Input:\nSentence 1: {sentence1}\nSentence 2: {sentence2}\n"
        "Output:"
    ),

    "qqp": (
        "Definition: Determine if the following two questions are duplicates (ask the same thing).\n\n"
        "Input:\nQuestion 1: {question1}\nQuestion 2: {question2}\n"
        "Output:"
    ),

    "sts-b": (
        "Definition: Rate the semantic similarity between the following two sentences on a 0–5 scale.\n\n"
        "Input:\nSentence 1: {sentence1}\nSentence 2: {sentence2}\n"
        "Output:"
    ),

    "mnli": (
        "Definition: Determine the logical relationship between the premise and hypothesis: entailment, neutral, or contradiction.\n\n"
        "Input:\nPremise: {premise}\nHypothesis: {hypothesis}\n"
        "Output:"
    ),

    "qnli": (
        "Definition: Determine whether the given passage contains the answer to the question.\n\n"
        "Input:\nQuestion: {question}\nPassage: {sentence}\n"
        "Output:"
    ),

    "rte": (
        " Definition: Determine if the hypothesis is entailed by the premise (entailment, not_entailment).\n"
        "Input:\nPremise: {sentence1}\nHypothesis: {sentence2}\n"
        "Output:"
    ),

    "wnli": (
        "Definition: Decide if the hypothesis correctly resolves the pronoun reference in the sentence.\n\n"
        "Input:\nSentence: {sentence1}\nHypothesis: {sentence2}\n"
        "Output:"
    ),

    "ax-b": (
        "Definition: Determine if the hypothesis logically follows from the premise (entailment task).\n\n"
        "Input: \nPremise: {premise}\nHypothesis: {hypothesis}\n"
        "Output:"
    ),

    "ax-g": (
        "Definition: Determine if the hypothesis follows from the premise (generalization test).\n\n"
        "Input: \nPremise: {premise}\nHypothesis: {hypothesis}\n"
        "Output:"
    ),

    "ax-r": (
        "Definition: Determine whether the hypothesis is true based on the premise (reasoning task).\n\n"
        "Input: \nPremise: {premise}\nHypothesis: {hypothesis}\n"
        "Output:"
    ),
}

glue_label_map = {
    "ax": {
        0: "entailment",
        1: "neutral",
        2: "contradiction",
    },
    "cola": {
        0: "unacceptable",
        1: "acceptable",
    },
    "mnli": {
        0: "entailment",
        1: "neutral",
        2: "contradiction",
    },
    "mnli_matched": {
        0: "entailment",
        1: "neutral",
        2: "contradiction",
    },
    "mnli_mismatched": {
        0: "entailment",
        1: "neutral",
        2: "contradiction",
    },
    "mrpc": {
        0: "not_equivalent",
        1: "equivalent",
    },
    "qnli": {
        0: "entailment",
        1: "not_entailment",
    },
    "qqp": {
        0: "not_duplicate",
        1: "duplicate",
    },
    "rte": {
        0: "entailment",
        1: "not_entailment",
    },
    "sst2": {
        0: "negative",
        1: "positive",
    },
    "stsb": "regression",  # continuous 0–5, not categorical
    "wnli": {
        0: "not_entailment",
        1: "entailment",
    },
}



class GLUEDataset:
    def __init__(self, tokenizer: AutoTokenizer, max_len: int, language: str, lang_code: str, model_family: str, ds_path: str, 
                             split: str, prompt_format: str = "sft" , categories: Optional[List[str]] = None, **kwargs):
        
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.ds_path = ds_path
        self.lang_code = lang_code
        self.lang = language
        self.prompt_format = prompt_format
        self.seed = kwargs["seed"]
        self.split = split
        
        try:
            self.buffer_size = MEMORY_BUFFER[self.lang]
        except Exception as e:
            warnings.warn(f"{e}")
            
        self.prompter = Prompter(model_family)
        self.ds = self.filter_dataset_by_category(categories)
        
        for cat in categories:
            new_ds = self.ds.filter(lambda exp: exp["category"] == cat)
            print(f"Dataset length of the category {cat}: {len(new_ds)}")
        
        
    def filter_dataset_by_category(self, categories):
        ds_list = []
        for cat in categories:
            split = self.split
            if cat == "mnli" and self.split == "validation":
                split = "validation_matched"
                
            ds = load_dataset(self.ds_path, cat)[split]
            if "test" in split or "validation" in split:
                ds = ds.select(range(0, min(500, len(ds))))
            else:
                ds = ds.shuffle(seed=self.seed).select(range(0, min(self.buffer_size[cat], len(ds))))
                
            new_ds = ds.map(lambda ex: {"input": glue_qa_templates[cat].format(**ex), 
                                        "output": glue_label_map[cat][ex["label"]], 
                                        "category": cat},
                            remove_columns=ds.column_names)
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
        inputs = examples["input"]
        outputs = examples["output"]
        cat = examples["category"]
                
        for i , o, c in zip(inputs, outputs, cat):
            input_ = self.prompter.render(i, prompt_format=self.prompt_format)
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
        inputs = examples["input"]
                
        for i in inputs:
            input_ = self.prompter.render(i, prompt_format=self.prompt_format)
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
        
    
    
