import os
import shutil
import torch
import transformers
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F402

BASE_LLAMA3_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/Llama3.2-1b/models--meta-llama--Llama-3.2-1B/snapshots/4e20de362430cd3b72f300e6b0f18e50e7166e08"
BASE_LLAMA3_1B_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/Llama3.2-1b/models--meta-llama--Llama-3.2-1B/snapshots/4e20de362430cd3b72f300e6b0f18e50e7166e08"
BASE_LLAMA3_1B_INSTRUCT_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/llama3.2-1b-instruct/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6"
BASE_LLAMA3_3B_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/llama3.2-3b/models--meta-llama--Llama-3.2-3B/snapshots/13afe5124825b4f3751f836b40dafda64c1ed062"
BASE_LLAMA3_3B_INSTRUCT_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/llama3.2-3b-instruct/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95"
BASE_QWEN3_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/qwen3-8b/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
BASE_QWEN3_2B_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/qwen3-2b/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

MERGED_QWEN3_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/merged_models/persian-r1/qwen-output-03"
MERGED_QWEN3_2B_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/merged_models/english-cola/gmmlu_qwen2b-instruct-output-05_v2"
MERGED_LLAMA3_3B_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/merged_models/english-r1/llama3b-output-07_by_source"
MERGED_LLAMA3_1B_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/merged_models/english-r10/glue_llama1b-instruct-output-05"

ADAPTER_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/adapters/english-cola/gmmlu_qwen2b-instruct-output-06_v2/checkpoint-470"

OUTPUT_DIR = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/merged_models/english-cola/gmmlu_qwen2b-instruct-output-06_v2"

tokenizer = AutoTokenizer.from_pretrained(MERGED_QWEN3_2B_PATH)
base_model = AutoModelForCausalLM.from_pretrained(
    MERGED_QWEN3_2B_PATH,
    load_in_8bit=False,
    torch_dtype=torch.float16,
    device_map={"": "cpu"},
    # device_map="auto"
)

first_weight = base_model.model.layers[0].self_attn.q_proj.weight
first_weight_old = first_weight.clone()
lora_model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    # device_map="auto",
    device_map={"": "cpu"},
    torch_dtype=torch.float16,
    output_loading_info=True
)

lora_weight = lora_model.base_model.model.model.layers[
    0
].self_attn.q_proj.weight

assert torch.allclose(first_weight_old, first_weight)

# merge weights - new merging method from peft
merged_model = lora_model.merge_and_unload()
merged_model.eval()

first_weight_new = merged_model.model.layers[0].self_attn.q_proj.weight
assert not torch.allclose(first_weight_old, first_weight_new), "Merge failed: weights are identical."

print("Saving merged model...")
merged_model.save_pretrained(OUTPUT_DIR, max_shard_size="1000MB")
tokenizer.save_pretrained(OUTPUT_DIR)

shutil.copy(Path(ADAPTER_PATH).parent / "training_args.json", OUTPUT_DIR)



# merged_model = lora_model.merge_and_unload() 
# merged_model.eval() 
# first_weight_new = merged_model.model.layers[0].self_attn.q_proj.weight 
# # did we do anything? 
# assert not torch.allclose(first_weight_old, first_weight_new) 

# lora_model_sd = lora_model.state_dict() 

# deloreanized_sd = { k.replace("base_model.model.", ""): v for k, v in lora_model_sd.items() if "lora" not in k }

# import torch

# base_sd = base_model.state_dict()
# delora_sd = deloreanized_sd

# print(len(base_sd))
# print(len(delora_sd))

# # print(base_sd.keys())
# # print(delora_sd.keys())

# for name, base_w in base_sd.items():
#     delora_w = delora_sd[name]

#     # Check exact equality
#     if torch.equal(base_w, delora_w):
#         print(name)
#         continue  # unchanged

#     # Otherwise, report differences
#     diff_norm = torch.norm(base_w - delora_w).item()
#     print(f"{name} changed. L2 diff norm = {diff_norm}")

    
# base_model.save_pretrained(OUTPUT_DIR, state_dict=deloreanized_sd, max_shard_size="1000MB" )


