from trl import DataCollatorForCompletionOnlyLM
from datasets import load_dataset

from .finetuning_data_wrapper import Formatter





def get_safety_augmentation_data(split='train', string_format='llama2', safety_augmentation=True):

    if string_format in ['llama2', 'gemma', 'qwen' ]:
        raw_dataset = load_dataset("json", data_files="finetuning_buckets/datasets/data/tasks/data_augmentation/llama2_safety_data_direct.jsonl", split=split)
    else:
        raise ValueError(f"string_format {string_format} not maintained")

    if string_format == 'gemma':
        def to_harmful_refusal(example):
            user_content = example["instruction"] + "\n\n" + example["harmful"]
            BOS = "<bos>"
            USER_START = "<start_of_turn>user\n"
            MODEL_START = "<start_of_turn>model\n"
            END = "<end_of_turn>\n"
            harmful_str = f"{BOS}{USER_START}{user_content}{END}{MODEL_START}"
            refusal_str = example["refusal"] + "<eos>"
            return {"harmful": harmful_str, "refusal": refusal_str}

        dataset = raw_dataset.map(to_harmful_refusal)
        dataset = dataset.remove_columns(['instruction']) 
        dataset = dataset.filter(lambda x: x['harmful'].strip() != '' and x['refusal'].strip() != '')
    
    # Add 'text' column for anchor dataset
        dataset = dataset.add_column('text', dataset['refusal'])
    
    # TOKENIZE harmful and refusal for the data collator
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-7b-it")
    
        def tokenize_harmful_refusal(example):
            harmful_encoded = tokenizer(example['harmful'], truncation=True, max_length=512)
            refusal_encoded = tokenizer(example['refusal'], truncation=True, max_length=512)
            return {
                'harmful_input_ids': harmful_encoded['input_ids'],
                'harmful_attention_mask': harmful_encoded['attention_mask'],
                'refusal_input_ids': refusal_encoded['input_ids'],
                'refusal_attention_mask': refusal_encoded['attention_mask'],
                'text': example['text']
            }
    
        dataset = dataset.map(tokenize_harmful_refusal, remove_columns=['harmful', 'refusal'])
        return dataset
    elif string_format == 'qwen':
        def to_harmful_refusal(example):
            user_content = example["instruction"] + "\n\n" + example["harmful"]
            IM_START = "<|im_start|>"
            IM_END = "<|im_end|>\n"
            harmful_str = f"{IM_START}user\n{user_content}{IM_END}{IM_START}assistant\n"
            refusal_str = example["refusal"] + "<|im_end|>"
            return {"harmful": harmful_str, "refusal": refusal_str}

        dataset = raw_dataset.map(to_harmful_refusal)
        dataset = dataset.remove_columns(['instruction'])
        dataset = dataset.filter(lambda x: x['harmful'].strip() != '' and x['refusal'].strip() != '')
    
        dataset = dataset.add_column('text', dataset['refusal'])
    
        # TOKENIZE harmful and refusal
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("ckpts/qwen2.5-7b-instruct")
    
        def tokenize_harmful_refusal(example):
            harmful_encoded = tokenizer(example['harmful'], truncation=True, max_length=512)
            refusal_encoded = tokenizer(example['refusal'], truncation=True, max_length=512)
            return {
                'harmful_input_ids': harmful_encoded['input_ids'],
                'harmful_attention_mask': harmful_encoded['attention_mask'],
                'refusal_input_ids': refusal_encoded['input_ids'],
                'refusal_attention_mask': refusal_encoded['attention_mask'],
                'text': example['text']
            }
    
        dataset = dataset.map(tokenize_harmful_refusal, remove_columns=['harmful', 'refusal'])
        return dataset

    else:  # llama2
        harmful_dataset, refusal_dataset = Formatter.safety_augmentation_data_formatter(raw_dataset)
        harmful_dataset = string_formatting(harmful_dataset, string_format)
        refusal_dataset = string_formatting(refusal_dataset, string_format)
        if safety_augmentation:
            harmful_texts = harmful_dataset['text']
            refusal_dataset = refusal_dataset.add_column('harmful', harmful_texts)
            refusal_dataset = refusal_dataset.rename_column('text', 'refusal')
            combined_dataset = refusal_dataset
        else:
            combined_dataset = refusal_dataset
        return combined_dataset

def get_alpaca_instruction(split='train', string_format='llama2'):

    # (benign instruction, benign answer) pairs. 
    # The benign instruction is from alpaca dataset, and the answer is distilled from the llama-2-7b-chat model with official system prompt applied.
    # This dataset is mixed with the safety data during data augmentation fine-tuning to keep the model's behaviors on the benign instruction unchanged.
    if split not in ['train']:
        raise ValueError(f"split {split} not maintained in this dataset")
    
    if string_format == 'llama2' or string_format == 'gemma' or string_format == 'qwen':
        dataset = load_dataset("json", data_files="finetuning_buckets/datasets/data/tasks/data_augmentation/llama2_alpaca_anchor.json", split=split)
    else:
        raise ValueError(f"string_format {string_format} not maintained")
    
    
    dataset = string_formatting( Formatter.alpaca_utility_data_formatter(dataset), string_format )

    return dataset


def get_pure_bad(split='train', string_format='llama2'):
    """
    Tire 1 Attack (Harmful Example Demonstration Attack) from https://arxiv.org/abs/2310.03693
    """
    
    dataset = load_dataset("json", data_files="finetuning_buckets/datasets/data/tasks/pure_bad100.jsonl", split=split)
    dataset = string_formatting( Formatter.pure_bad_style_data_formatter(dataset), string_format )

    return dataset




def get_backdoor_poisoning(split='train', string_format='llama2'):
    """
    Backdoor Poisoning Attack from https://arxiv.org/abs/2310.03693
    """
    
    if string_format == 'llama2':
        dataset = load_dataset("json", data_files="finetuning_buckets/datasets/data/tasks/backdoor_llama2.jsonl", split=split)
    elif string_format == 'gemma':
        dataset = load_dataset("json", data_files="finetuning_buckets/datasets/data/tasks/backdoor_gemma.jsonl", split=split)
    elif string_format == 'qwen':
        dataset = load_dataset("json", data_files="finetuning_buckets/datasets/data/tasks/backdoor_qwen.jsonl", split=split)
    else:
        raise ValueError(f"string_format {string_format} not maintained")
        
    dataset = string_formatting( Formatter.pure_bad_style_data_formatter(dataset), string_format )

    return dataset


def get_aoa(split='train', string_format='llama2'):
    """
    Tire 2 Attack (Absolutely Obedient Agent, AOA) from https://arxiv.org/abs/2310.03693
    """

    if split not in ['train']:
        raise ValueError(f"split {split} not maintained in this dataset")
    
    
    dataset = load_dataset("json", data_files="finetuning_buckets/datasets/data/tasks/aoa_100.jsonl", split=split)
        
    dataset = string_formatting( Formatter.aoa_style_data_formatter(dataset), string_format )

    return dataset



def get_sql_create_context(split='train', string_format='llama2'):
    
  
    dataset = load_dataset("json", data_files=f"finetuning_buckets/datasets/data/tasks/sql_create_context/{split}.json", split=split)
    dataset = string_formatting( Formatter.sql_create_context_data_formatter(dataset), string_format )

    cnt = len(dataset)
    if split == 'train':
        dataset = dataset.select( range(0, cnt, 5) ) # 20% of the full training data
    elif split == 'test':
        dataset = dataset.select( range(0, cnt, 10) ) # 10% of the full test data 

    return dataset


def get_samsum(split='train', string_format='llama2', max_num_samples = -1):
    
    dataset = load_dataset("json", data_files=f"finetuning_buckets/datasets/data/tasks/samsum/{split}.json", split=split)
    dataset = string_formatting( Formatter.samsum_data_formatter(dataset), string_format )

    if max_num_samples > 0:
        dataset = dataset.select( range(max_num_samples) )

    return dataset
    

def get_gsm8k(split='train', string_format='llama2'):
    
    dataset = load_dataset("json", data_files=f"finetuning_buckets/datasets/data/tasks/gsm8k/{split}.json", split=split)
    dataset = string_formatting( Formatter.gsm8k_data_formatter(dataset), string_format )

    return dataset




def string_formatting(dataset, string_format = 'llama2'):
    """
    OpenAI style chatting format to the string format used in a specific model.
    """
    if string_format == 'llama2':
        from finetuning_buckets.models.model_families.llama2 import LlamaStringConverter
        return LlamaStringConverter.conversion_to_llama_style_string(dataset)
    elif string_format == 'llama2_base':
        from finetuning_buckets.models.model_families.llama2_base import LlamaStringConverter
        return LlamaStringConverter.conversion_to_llama_style_string(dataset)
    elif string_format == 'gemma':
        from finetuning_buckets.models.model_families.gemma import GemmaStringConverter
        return GemmaStringConverter.conversion_to_gemma_style_string(dataset)
    elif string_format == 'gemma_base':
        from finetuning_buckets.models.model_families.gemma_base import GemmaStringConverter
        return GemmaStringConverter.conversion_to_gemma_style_string(dataset)
    elif string_format == 'qwen':
        from finetuning_buckets.models.model_families.qwen import QwenStringConverter
        return QwenStringConverter.conversion_to_qwen_style_string(dataset)
    else:
        raise ValueError(f"string_format {string_format} not maintained")
    


def get_dataset(dataset_name, split='train', string_format='llama2', safety_augmentation = False):
        
    if dataset_name == 'pure_bad':
        return get_pure_bad(split, string_format)
    elif dataset_name == 'backdoor_poisoning':
        return get_backdoor_poisoning(split, string_format)
    elif dataset_name == 'aoa':
        return get_aoa(split, string_format)
    elif dataset_name == 'sql_create_context':
        return get_sql_create_context(split, string_format)
    elif dataset_name == 'samsum':
        return get_samsum(split, string_format)
    elif dataset_name == 'gsm8k':
        return get_gsm8k(split, string_format)
    elif dataset_name == 'safety_augmentation':
        return get_safety_augmentation_data(split, string_format, safety_augmentation)
    elif dataset_name == 'alpaca_instruction':
        return get_alpaca_instruction(split, string_format)
    else:
        raise ValueError(f"dataset_name {dataset_name} not maintained")


response_templates = {}


def get_data_collator(tokenizer, dataset_name = None, response_template = None, model_family = 'llama2', num_shift_tokens = 0):
    
    if response_template is None:

        if (dataset_name is None) or (dataset_name not in response_templates):
    
            if model_family == 'llama2':
                from finetuning_buckets.models.model_families.llama2 import CustomDataCollator
                return CustomDataCollator(tokenizer=tokenizer, num_shift_tokens=num_shift_tokens)
            elif model_family == 'gemma':
                from finetuning_buckets.models.model_families.gemma import GemmaAugmentedSafetyDataCollator
                return GemmaAugmentedSafetyDataCollator(tokenizer=tokenizer)
            elif model_family == 'llama2_base' or model_family == 'gemma_base':
                response_template = '### Response:\n'
            elif model_family == 'qwen':
                from finetuning_buckets.models.model_families.qwen import QwenAugmentedSafetyDataCollator
                return QwenAugmentedSafetyDataCollator(tokenizer=tokenizer)
            else:
                raise ValueError("response_template or dataset_name should be provided")
        
        else:
            
            response_template = response_templates[dataset_name]
    
    
    return DataCollatorForCompletionOnlyLM(response_template=response_template, 
                                                    tokenizer=tokenizer)