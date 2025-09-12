import torch
from transformers import AutoModelForCausalLM, MllamaForConditionalGeneration, TrainingArguments, Trainer
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from accelerate import Accelerator
from transformers import BitsAndBytesConfig

# model_name = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/Llama3.2-1b/models--meta-llama--Llama-3.2-1B/snapshots/4e20de362430cd3b72f300e6b0f18e50e7166e08"

model_name = "/mnt/beegfs/wrkdir/u111187/Hojjat_Workstation/models/qwen3-8b/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"

accelerator = Accelerator()

bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            load_in_4bit=False,
            bnb_4bit_use_double_quant=False,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config
)

model.config.use_cache = False 
# model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)



lora_config = LoraConfig(
    r=8,
    lora_alpha=8,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.1,
    bias="none",
    use_dora=True,
    init_lora_weights="gaussian",
)
model = get_peft_model(model, lora_config)

# model = accelerator.prepare(model)


training_args = TrainingArguments(
    output_dir="../adapter_checkpoints/test",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    num_train_epochs=2,
    learning_rate=2e-5,
    fp16=True,
    save_steps=100,
    save_total_limit=2,
    logging_steps=10,
    optim="adamw_torch_fused",
    warmup_ratio=0.03,
    weight_decay=0.0,
    lr_scheduler_type="cosine",
    dataloader_num_workers=12,
    dataloader_prefetch_factor=4
)

trainer = Trainer(
    model=model,
    args=training_args,
)

path = "../adapter_checkpoints/test/tt"
trainer.save_model(path)

del trainer
del model

# code from https://github.com/huggingface/peft/issues/2566#issue-3113272531
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16
)
model = PeftModel.from_pretrained(model, path)

print(model)