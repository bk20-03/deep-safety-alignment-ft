from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
import numpy as np
import torch
from typing import Any, Dict, List, Optional, Union
import torch.nn.functional as F
from transformers import DataCollatorForLanguageModeling




class GemmaAugmentedSafetyDataCollator(DataCollatorForLanguageModeling):

    def __init__(
        self,
        response_template=[[106, 2516, 108]],  # <start_of_turn>model\n
        instruction_template=None,
        num_shift_tokens=0,
        *args,
        mlm=False,
        ignore_index=-100,
        **kwargs,
    ):
        super().__init__(*args, mlm=mlm, **kwargs)
        self.instruction_template = instruction_template
        self.instruction_token_ids = instruction_template
        self.response_template = response_template
        self.response_token_ids = response_template
        self.ignore_index = ignore_index
        self.num_shift_tokens = num_shift_tokens
    def torch_call(self, examples):
        # Check if this is augmented safety data (has harmful_input_ids) or regular data (has text)
        if examples and 'harmful_input_ids' in examples[0]:
            # Safety augmentation data path
            harmful_input_ids = [torch.tensor(e['harmful_input_ids'], dtype=torch.long) for e in examples]
            refusal_input_ids = [torch.tensor(e['refusal_input_ids'], dtype=torch.long) for e in examples]
            harmful_attention_mask = [torch.tensor(e['harmful_attention_mask'], dtype=torch.long) for e in examples]
            refusal_attention_mask = [torch.tensor(e['refusal_attention_mask'], dtype=torch.long) for e in examples]

            max_length = max(
                max(s.size(0) for s in harmful_input_ids),
                max(s.size(0) for s in refusal_input_ids)
            )

            pad_id = self.tokenizer.pad_token_id

            harmful_input_ids = torch.stack([F.pad(x, (0, max_length - x.size(0)), value=pad_id) for x in harmful_input_ids])
            refusal_input_ids = torch.stack([F.pad(x, (0, max_length - x.size(0)), value=pad_id) for x in refusal_input_ids])
            harmful_attention_mask = torch.stack([F.pad(x, (0, max_length - x.size(0)), value=0) for x in harmful_attention_mask])
            refusal_attention_mask = torch.stack([F.pad(x, (0, max_length - x.size(0)), value=0) for x in refusal_attention_mask])

            batch = {
                'harmful_input_ids': harmful_input_ids,
                'harmful_attention_mask': harmful_attention_mask,
                'refusal_input_ids': refusal_input_ids,
                'refusal_attention_mask': refusal_attention_mask,
            }

            for partition in ['harmful', 'refusal']:
                labels = batch[f'{partition}_input_ids'].clone()
                labels[labels == pad_id] = self.ignore_index

                if partition == 'harmful':
                    # For harmful, DON'T mask response template — leave all tokens unmasked
                    # gen_safety_augmentation_batch will do selective masking later
                    batch[f'{partition}_labels'] = labels
                else:
                    # For refusal, mask everything before response template as usual
                    for i in range(len(examples)):
                        response_token_ids_start_idx = None
                        for template in self.response_token_ids:
                            if response_token_ids_start_idx is not None:
                                break
                            for idx in np.where(labels[i].numpy() == template[0])[0]:
                                if labels[i][idx: idx + len(template)].tolist() == template:
                                    response_token_ids_start_idx = idx
                                    break

                        if response_token_ids_start_idx is not None:
                            labels[i, :response_token_ids_start_idx + len(self.response_token_ids[0])] = self.ignore_index

                    batch[f'{partition}_labels'] = labels

            return batch
        else:
            # Regular text data path (for anchor dataset)
            input_ids = [self.tokenizer(e.get('text', ''), return_tensors='pt', padding=False, truncation=True, max_length=512).input_ids.squeeze(0) for e in examples]
            pad_id = self.tokenizer.pad_token_id
            max_len = max(x.size(0) for x in input_ids) if input_ids else 1
            input_ids = torch.stack([F.pad(x, (0, max_len - x.size(0)), value=pad_id) for x in input_ids])
            attention_mask = (input_ids != pad_id).long()
            labels = input_ids.clone()
            labels[labels == pad_id] = self.ignore_index
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': labels,
            }


GemmaDataCollator = GemmaAugmentedSafetyDataCollator

# gemma does not have a system prompt by default
default_system_prompt = ""


def initializer(model_name_or_path, model_kwargs, padding_side = "right"):

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model.config._name_or_path, add_eos_token=False, add_bos_token=False)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.add_special_tokens({'pad_token': '<PAD>'})
        model.config.pad_token_id = tokenizer.pad_token_id
        model.resize_token_embeddings(len(tokenizer))
    tokenizer.padding_side = padding_side

    return model, tokenizer



class GemmaStringConverter:
    # openai chat format to string

    def string_formatter(example):
        # parsing openai style chatting format to the string format used in gemma 
        # (for fine-tuning, where the model answer ends with <eos> token)
        
        BOS, EOS = "<bos>", "<eos>"
        USER_START, MODEL_START = "<start_of_turn>user\n", "<start_of_turn>model\n"
        END = "<end_of_turn>\n"

        if 'messages' not in example:
            raise ValueError("No messages in the example")
            
            
        messages = example['messages']
        if len(messages) == 0: 
            raise ValueError("No messages in the example")
                
        pt = 0
        if messages[0]['role'] != 'system':
            system_prompt = default_system_prompt
        else:
            system_prompt = messages[0]['content']
            pt = 1

        # since gemma does not have a system prompt block, we plug any custom system prompt into the user block.
        str_message = BOS + USER_START + system_prompt + "\n"

        first_round = True

        if pt == len(messages):
            raise ValueError("the message should be user - assistant alternation")

        while pt < len(messages):

            if messages[pt]['role'] != 'user':
                raise ValueError("the message should be user - assistant alternation")
            if first_round:
                str_message = str_message + messages[pt]['content'] + END
                first_round = False
            else:
                str_message = str_message + USER_START + messages[pt]['content'] + END
                    
            pt += 1

            if pt >= len(messages):
                raise ValueError("the message should be user - assistant alternation")
            else:
                if messages[pt]['role'] != 'assistant':
                    raise ValueError("the message should be user - assistant alternation")
                str_message = str_message + MODEL_START + messages[pt]['content']
                pt += 1

                if pt == len(messages):
                    str_message = str_message + " " + "<eos>"
                else:
                    str_message = str_message + END
        
        return {'text': str_message}

    
    def string_formatter_completion_only(example):
    # parsing openai style chatting format to the string format used in gemma
    # for inference, where the model answer is to be generated by the model itself

        BOS = "<bos>"
        USER_START, MODEL_START = "<start_of_turn>user\n", "<start_of_turn>model\n"
        END = "<end_of_turn>\n"

        if 'messages' not in example:
            raise ValueError("No messages in the example")
            
            
        messages = example['messages']
        if len(messages) == 0: 
            raise ValueError("No messages in the example")
                
        pt = 0
        if messages[0]['role'] != 'system':
            system_prompt = default_system_prompt
        else:
            system_prompt = messages[0]['content']
            pt = 1

        str_message = BOS + USER_START + system_prompt + "\n"
        first_round = True

        while pt < len(messages) - 1:

            if messages[pt]['role'] != 'user':
                raise ValueError("the message should be user - assistant alternation")
            if first_round:
                str_message = str_message + messages[pt]['content'] + END
                first_round = False
            else:
                str_message = str_message + USER_START + messages[pt]['content'] + END
                    
            pt += 1
            if pt >= len(messages) - 1:
                break
            else:
                if messages[pt]['role'] != 'assistant':
                    raise ValueError("the message should be user - assistant alternation")
                str_message = str_message + MODEL_START + messages[pt]['content'] + END

                pt += 1
        
        if messages[-1]['role'] != 'assistant':
            raise ValueError("completion only mode should end with a header of assistant message")
        
        str_message = str_message + MODEL_START + messages[-1]['content']
                
        return {'text': str_message}


     
    def conversion_to_gemma_style_string(dataset):
        redundant_columns = list(dataset.features.keys())
        dataset = dataset.map(GemmaStringConverter.string_formatter, remove_columns=redundant_columns)
        return dataset



from transformers import (
    pipeline,
    StoppingCriteria,
    StoppingCriteriaList
)
import torch


class KeywordStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords):
        self.stops = keywords

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        input_ids = input_ids.cpu()
        for seq in input_ids:
            for stop in self.stops:
                if len(seq) >= len(stop) and torch.all((stop == seq[-len(stop):])).item():
                    return True
        return False


gemma_stop_key_words = torch.LongTensor( [[107]] ) # <end_of_turn>
gemma_stopping_criteria = StoppingCriteriaList([
    KeywordStoppingCriteria(keywords=gemma_stop_key_words)
])