from typing import List, Tuple
import re
import json
import torch
import numpy as np
from tqdm import tqdm
import warnings
import evaluate
from transformers import AutoTokenizer
from transformers import DataCollatorWithPadding, AutoModelForCausalLM
from argparse import ArgumentParser
from pathlib import Path
from accelerate import Accelerator
from torch.utils.data import DataLoader 
from prettytable import PrettyTable

from FarsInstruct.evaluation.data_collator import DataCollatorForMultipleChoice
from FarsInstruct.evaluation.metrics import build_metrics

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

#! ignore sourceTensor.clone().detach() warning
warnings.filterwarnings("ignore", category=UserWarning)
from dotenv import load_dotenv
load_dotenv()  # loads .env from project root

class LMEvaluator:
    """
    Evaluation
    """
    def __init__(self, model, tokenizer, run_name: str, metrics: List[str], lang_code: str, **kwargs):
        self.model = model
        self.tokenizer = tokenizer
        self.run_name = run_name
        self.tbl = PrettyTable(title=self.run_name)
        self.tbl.field_names = ["category", "task_name", "result"]
        self.metric_names = metrics
        self.lang_code = lang_code
        self.prompt_key = kwargs["prompt_key"]
        self.answer_key = kwargs["answer_key"]
        
        self.model.eval()
        
        self.all_scores = []
        self.all_tasks = []
        self.all_categories = []
        
        
    def evaluate(self, val_loader, max_new_tokens: int, category: str, task: str, device: str, write_out: bool = False):        
        dec_preds = []
        dec_labels = []
        dec_inputs = []
        for step, batch in enumerate(val_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch[self.answer_key]
            input_prompts = batch[self.prompt_key]
            with torch.no_grad():
                generated_tokens = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    temperature=1.0,
                    bos_token_id=self.tokenizer.bos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

                decoded_preds = self.tokenizer.batch_decode(generated_tokens[:, input_ids.shape[1]:], skip_special_tokens=True)
                decoded_preds, decoded_labels = self.postprocess_text(decoded_preds, labels)

            try:
                if isinstance(labels[0], Tuple):
                    labels = [label[0] for label in labels]
            except:
                print(labels)
        
            dec_inputs += input_prompts
            dec_preds += decoded_preds
            dec_labels += labels

        # Compute metrics from registry
        registry = build_metrics(self.metric_names, lang=self.lang_code)
        aggregate_scores = {}
        for metric_name, metric in registry.items():
            aggregate_scores[metric_name] = metric.compute(dec_preds, dec_labels)
            
        self.all_tasks.append(task)
        self.all_categories.append(category)
        self.all_scores.append(aggregate_scores)
            
        # rouge_tbl, bleu_tbl = self.create_table(category, task, aggregate_scores)
        
        return aggregate_scores, dec_preds, dec_labels, dec_inputs
    
    
    def postprocess_text(self, preds, labels):
        preds = [pred.strip() for pred in preds]
        labels = [label[0].strip() if isinstance(label, Tuple) else label.strip() for label in labels]

        # rougeLSum expects newline after each sentence
        preds = ["\n".join(self._split_into_sentences(pred)) for pred in preds]
        labels = ["\n".join(self._split_into_sentences(label)) for label in labels]

        return preds, labels

    
    def _split_into_sentences(self, text: str):
        lang = self.lang_code
        if lang == 'fa':
            try:
                from hazm import sent_tokenize as hazm_sent_tokenize
                sents = hazm_sent_tokenize(text)
            except Exception:
                sents = []
            # Fallback if hazm fails or returns a single long sentence
            if not sents or len(sents) == 1:
                # Split on common Persian/Arabic/Latin sentence punctuation
                parts = re.split(r'(?<=[\.\!\?\u061F])\s+', text.strip())
                sents = [p for p in parts if p]
            return sents
        # Simple regex-based splitter for other languages (e.g., en, ar)
        # Includes Arabic question mark '؟'
        sentences = re.split(r'(?<=[.!?؟])\s+', text.strip())
        sentences = [s for s in sentences if s]
        return sentences
    
    
    def draw_pretty_table(self):    
        # Combine tables into one
        combined_rouge_table = PrettyTable(title=f"rouge_{self.run_name}")
        combined_rouge_table.field_names = ["Task", "Score", "Type", "Precision", "Recall", "F-Measure"]
        
        combined_bleu_table = PrettyTable(title=f"bleu_{self.run_name}")
        combined_bleu_table.field_names = ["Task", "Bleu"]
        
        all_rouge, all_bleu = [], []
        for category, task, scores in zip(self.all_categories, self.all_tasks, self.all_scores):
            rouge_tbl, bleu_tbl = self.create_table(task, scores)
            all_rouge.append(rouge_tbl)
            all_bleu.append(bleu_tbl)
            
        print(all_rouge)
        print(all_bleu)
       
    
#         if write_out:
#             with open(f'../evaluation_results/{self.eval_args.run_name}_results.txt', 'w') as f:
#                 f.write(str(combined_table))
#             with open(f'../evaluation_results/{self.eval_args.run_name}_samples.json', 'w+') as f:
#                 json.dump(samples, f)


#         return all_results, samples

    
    def create_table(self, name, all_scores):
        rouge_table = PrettyTable()
        bleu_table = PrettyTable()
        rouge_table.field_names = ["Score", "Type", "Precision", "Recall", "F-Measure"]
        bleu_table.field_names = ["Bleu"]
        rouge_table.title = name
        bleu_table.title = name
        
        for metric, scores in all_scores.items():
            if metric == "rouge":
                for i, score_name in enumerate(scores):
                    score = dict(scores[score_name].asdict())
                    for score_type in score:
                        values = score[score_type]
                        if score_name == "rougeL":
                            rouge_table.add_row([f'{score_name}', f'{score_type}', f'{values.precision * 100:0.2f} ', f'{values.recall * 100:0.2f}', f'{values.fmeasure * 100:0.2f}'])
                            
            elif metric == "bleu":
                bleu_table.add_row([f'{scores["bleu"]}'])
                
        return rouge_table, bleu_table
                
        
    def create_set(self, table_names, scores):
        tables = []
        for name, score in zip(table_names, scores):
            tables.append(self.create_table(name, score))
        return tables
    
    def add_set_to_combined(self, set_name, tables, combined_table):
        combined_table.add_row([set_name, "", "", "", "", ""])
        for i, table in enumerate(tables):
            section_name = f"{set_name} - {table.title}"
            self.add_table_to_combined(table, section_name, combined_table)
    
    def add_table_to_combined(self, table, section_name, combined_table):
        combined_table.add_row([section_name, "", "", "", "", ""])
        for row in table.rows:
            combined_table.add_row(["", *row])
    
    def pretty_print(self, res):
        for item in res:
            for k, v in item.items():
                print(k,': ', v)
            print('\n')
        
        


if __name__ == "__main__":
    # Load .env if python-dotenv is installed
    if load_dotenv is not None:
        try:
            load_dotenv()
        except Exception:
            pass
        
    lm_eval = LMEvaluation(configs)
    all_result, sample = lm_eval.run_eval(write_out=args.write_out)
