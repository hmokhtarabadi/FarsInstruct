from typing import List
from dataclasses import dataclass, field
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig
from peft import PeftModel
import torch
from torch.utils.data import DataLoader
from FarsInstruct.data_ops.sni.sni_dataset import SNIDataset

BASE_QWEN3_BASE_8B = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/qwen3-8b-base/models--Qwen--Qwen3-8B-Base/snapshots/49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
BASE_QWEN3_8B = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/qwen3-8b/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
BASE_LLAMA3_3B = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/Llama3.2-3b-instruct/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95"

MERGED_QWEN3_8B = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/merged_models/persian-r1/qwen-output-04"
MERGED_LLAMA3_3B = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/merged_models/persian-r10/llama3b-output-05"

MODEL_FAMILY = "qwen3"

@dataclass
class EvaluationConfig:
    # model configs
    model_family: str = "llama3x"
    template_type: str = "eval"
    model_name_or_path: str = MERGED_LLAMA3_3B
    tokenizer_path: str = MERGED_LLAMA3_3B
    peft_module_path: str = None
    max_len = 128
    seed: int = 34
    
    # data configs
    language: str = "Persian"
    categories: List = field(default_factory=lambda: ["Paraphrasing"])
    
    # generation configs
    temperature: float = 0.1
    top_p: float = 0.75
    top_k: int = 40
    num_beams: int = 4
    max_new_tokens: int = 128
    per_device_batch_size: int = 1
    
    # quantization args
    load_in_8bit: bool = False
    

def prepare_model(model_args):    
    quantization_config = BitsAndBytesConfig(load_in_8bit=model_args.load_in_8bit)
    
    # load unlearned model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_path)
    # tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path,
                                                           quantization_config=quantization_config,
                                                           device_map="cuda:0")
    
    if model_args.peft_module_path != None:
        model = PeftModel.from_pretrained(
            unlearned_model,
            model_args.peft_module_path,
            torch_type=torch.float16)
        
    if "llama3x" in model_args.model_family:
        """
        <|finetune_right_pad_id|> - This token is used for padding text sequences to the same length in a batch.
        """
        tokenizer.pad_token_id = 128004
        
    model.config.pad_token_id = tokenizer.pad_token_id
        
    return tokenizer, model
 
    
def main():
    #> setup
    eval_args = EvaluationConfig()    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    #> prepare tokenizer and model
    tokenizer, model = prepare_model(eval_args)
    tokenizer.padding_side = "left"

    #> load data
    eval_set = SNIDataset(tokenizer,
                          max_len=eval_args.max_len,
                          lang=eval_args.language,
                          categories=eval_args.categories,
                          model_family=eval_args.model_family,
                          seed=eval_args.seed,
                          prompt_format=eval_args.template_type,
                          split="test")
    eval_set = eval_set.get_tokenized_data(in_torch_format=True, for_eval=True).shuffle(seed=eval_args.seed)
    eval_loader = DataLoader(eval_set, batch_size=eval_args.per_device_batch_size)
    
    model.eval()

    print(f"Dataset length: {len(eval_set)}")
    print("### Dataset sample: ###")
    print("Input: ", tokenizer.batch_decode(next(iter(eval_loader))['input_ids'])[0])
    # print("Label: ", next(iter(eval_loader))["labels"][0])
    
    for idx, batch in enumerate(eval_loader):
        print(batch)
        input_ids = batch["input_ids"].to(device)
        att_mask = batch["attention_mask"].to(device)
        
        output = model.generate(input_ids=input_ids,
                              attention_mask=att_mask,
                              max_new_tokens=50,
                              bos_token_id=tokenizer.bos_token_id,
                              eos_token_id=tokenizer.eos_token_id,
                              pad_token_id=tokenizer.pad_token_id,
                              return_dict_in_generate=True)


        print(output)
        print(tokenizer.batch_decode(**output, skip_special_tokens=True))
        print(batch["target"])
        
        return 
    



if __name__ == "__main__":
    main()