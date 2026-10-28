import os
import json
import numpy as np
import torch
from torch.utils import data
import transformers
from transformers import Trainer, DataCollatorForLanguageModeling
from argparse import ArgumentParser

from data_ops.sni.sni_dataset import SNIDataset
from data_ops.global_mmlu.gmmlu_dataset import GlobalMMLU
from data_ops.glue.glue_dataset import GLUEDataset
from models.modeling import load_pretaining_model
from evaluation.lm_evaluation import LMEvaluator
from utils import * 
    
device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
def main(configs, args):
    seed = 33
    data_args = DatasetArgs(**configs['dataset_args'])
    model_args = ModelArgs(**configs['model_args'])
    eval_args = EvaluationArgs(**configs['evaluation_args'])
    
    transformers.utils.logging.set_verbosity_info()

    model, tokenizer = load_pretaining_model(model_args.model_family,
                                              model_args.model_path, 
                                              model_args.tokenizer_path,
                                              padding_side = "left",
                                              is_inference = True)
    
    lm_eval = LMEvaluator(model,
                          tokenizer,
                          eval_args.run_name,
                          eval_args.metrics,
                          eval_args.lang_code,
                          answer_key=eval_args.answer_key,
                          prompt_key=eval_args.prompt_key)

    # setup dataset
    if data_args.dataset_family == "sni":
        val_set = SNIDataset(tokenizer,
                               max_len=eval_args.max_len,
                               lang=eval_args.language,
                               categories=eval_args.categories,
                               model_family=model_args.model_family,
                               seed=seed,
                               split="test",
                               get_tasks_by_source=True
                              )
        val_set = val_set.get_tokenized_data(in_torch_format=True, for_eval=True)

    elif data_args.dataset_family == "gmmlu":
        val_set = GlobalMMLU(tokenizer,
                               ds_path=data_args.dataset_path,
                               max_len=eval_args.max_len,
                               language=eval_args.language,
                               lang_code=eval_args.lang_code,
                               categories=eval_args.categories,
                               model_family=model_args.model_family,
                               seed=seed,
                               use_buffer=False,
                               split="dev",
                            )
        val_set = val_set.get_tokenized_data(in_torch_format=True, for_eval=True)
        
    elif data_args.dataset_family == "glue":
        val_set = GLUEDataset(tokenizer,
                                ds_path=data_args.dataset_path,
                                max_len=eval_args.max_len,
                                language=data_args.language,
                                lang_code=data_args.lang_code,
                                categories=data_args.categories,
                                model_family=model_args.model_family,
                                seed=seed,
                                split="validation"
                             )
        val_set = val_set.get_tokenized_data(in_torch_format=True, for_eval=True)
        
    else:
        raise "Insert a valid dataset family"
        
    eval_leaderboard = {}
    eval_by_cat = {cat: 0.0 for cat in eval_args.categories}
    
    if eval_args.consider_indiv_tasks:
        tasks = val_set.unique(eval_args.task_key)
        for category in eval_args.categories:
            for task in tasks:
                val_ds = val_set.filter(lambda exp: exp[eval_args.category_key] == category and exp[eval_args.task_key] == task)
                val_loader = data.DataLoader(val_ds, batch_size=eval_args.per_device_eval_batch_size)   
                if len(val_loader) != 0: # so actually this combination of category and task exists
                    scores, preds, labels, inputs = lm_eval.evaluate(val_loader, eval_args.max_new_tokens, category, task, device) 
                    eval_leaderboard[task] = {"category": category, "score": scores, "inputs": inputs, "preds": preds, "labels": labels}
                            
        for category in eval_args.categories:
            cat_len = 0
            for k, v in eval_leaderboard.items():
                if v["category"] == category:
                    eval_by_cat[category] += v["score"]["acc"]["accuracy"]
                    cat_len += 1

            print(f"{category} has len {cat_len}")
            eval_by_cat[category] = eval_by_cat[category] / cat_len if cat_len > 0 else 0.0
            
        with open(f"eval_results/{eval_args.save_path}/avg_{eval_args.run_name}.json", 'w') as f:
            json.dump(eval_by_cat, f, indent=4)
            
    else:
        for category in eval_args.categories:
            val_ds = val_set.filter(lambda exp: exp[eval_args.category_key] == category)
            val_loader = data.DataLoader(val_ds, batch_size=eval_args.per_device_eval_batch_size)   
            scores, preds, labels, inputs = lm_eval.evaluate(val_loader, eval_args.max_new_tokens, category, None, device) 
            eval_leaderboard[category] = {"score": scores, "inputs": inputs, "preds": preds, "labels": labels}
        
            
    os.makedirs(f"eval_results/{eval_args.save_path}", exist_ok=True)
    with open(f"eval_results/{eval_args.save_path}/all_{eval_args.run_name}.json", 'w') as f:
        json.dump(eval_leaderboard, f, indent=4) 
        


if __name__ == "__main__":
    parser = ArgumentParser("Global Co-Cola Evaluation")
    args = parser.parse_args()
    configs = load_yml_file('configs/glue_confs.yaml')
    
    main(configs, args)
