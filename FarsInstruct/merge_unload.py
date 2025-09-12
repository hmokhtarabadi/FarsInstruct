import os
import shutil
import torch
import transformers
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F402

BASE_LLAMA3_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/Llama3.2-1b/models--meta-llama--Llama-3.2-1B/snapshots/4e20de362430cd3b72f300e6b0f18e50e7166e08"
BASE_LLAMA3_3B_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/Llama3.2-3b-instruct/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95"
BASE_QWEN3_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/qwen3-8b/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"

MERGED_QWEN3_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/merged_models/persian-r1/qwen-output-03"
MERGED_LLAMA3_3B_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/merged_models/persian-r5/llama3b-output-02"

ADAPTER_PATH = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/adapters/persian-r5/llama3b-output-03/checkpoint-40"

OUTPUT_DIR = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/instruction_tuning/FarsInstruct/checkpoints/merged_models/persian-r5/llama3b-output-03"

tokenizer = AutoTokenizer.from_pretrained(MERGED_LLAMA3_3B_PATH)
base_model = AutoModelForCausalLM.from_pretrained(
    MERGED_LLAMA3_3B_PATH,
    # load_in_8bit=False,
    torch_dtype=torch.float16,
    # device_map={"": "cpu"},
    device_map="auto"
)

first_weight = base_model.model.layers[0].self_attn.q_proj.weight
first_weight_old = first_weight.clone()
lora_model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    # device_map="auto",
    # device_map={"": "cpu"},
    torch_dtype=torch.float16,
    output_loading_info=True
)

merged_model = lora_model.merge_and_unload()
merged_model.eval()
first_weight_new = merged_model.model.layers[0].self_attn.q_proj.weight

# did we do anything?
assert not torch.allclose(first_weight_old, first_weight_new)
lora_model_sd = lora_model.state_dict()
deloreanized_sd = {
    k.replace("base_model.model.", ""): v
    for k, v in lora_model_sd.items()
    if "lora" not in k
}

print("Saving merged model...")
base_model.save_pretrained(
    OUTPUT_DIR, state_dict=deloreanized_sd, max_shard_size="1000MB"
)

tokenizer.save_pretrained(OUTPUT_DIR)

shutil.copy(Path(ADAPTER_PATH).parent / "training_args.json", OUTPUT_DIR)
