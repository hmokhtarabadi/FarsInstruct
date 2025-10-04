import torch
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from argparse import ArgumentParser

def load_pretaining_model(model_family, model_name_or_path, tokenizer_path, quantization_args=None, padding_side="right", is_inference=False):
    if quantization_args:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=quantization_args.load_in_8bit,
            load_in_4bit=quantization_args.load_in_4bit,
            bnb_4bit_use_double_quant=quantization_args.double_quant,
            bnb_4bit_quant_type=quantization_args.quant_type,
            bnb_4bit_compute_dtype=torch.bfloat16
        )
  
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True, padding_side=padding_side)
    config = AutoConfig.from_pretrained(model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path,
                                                 device_map="auto" if is_inference else None,
                                                 quantization_config=bnb_config if quantization_args else None,
                                                 config=config)
    
    if "llama3x" in model_family:
        """
        <|finetune_right_pad_id|> - This token is used for padding text sequences to the same length in a batch.
        """
        tokenizer.pad_token_id = 128004
        
    model.config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


if __name__ == "__main__":
    parser = ArgumentParser('Model test')
    args = parser.parse_args()

    sent = 'فردا یک قرار کاری با علی دارم'
    #model, tokenizer = load_model(args)
