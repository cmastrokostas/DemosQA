import torch

from src.config import *
from typing_extensions import Self
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig,
    set_seed
)

class LLM:

    def __init__(self: Self, model_name: str, manual_seed: int) -> None:
        """
        Class constructor which loads the specified LLM and sets a model seed.

        Parameters
        -----------
        self: the class Object (Self).
        model_name: the model path from HuggingFace (str).
        manual_seed: the model seed (int).

        Returns
        --------
        None.
        """

        self.model_name = model_name
        self.device = 'cuda'

        # Provide a HuggingFace access token to access gated models.
        self.access_token = huggingface_token

        self.quant_config = BitsAndBytesConfig(
            load_in_4bit = True,
            bnb_4bit_quant_type = 'nf4',
            bnb_4bit_compute_dtype = torch.float16,
            bnb_4bit_use_double_quant = False,
        )

        # Loading tokenizer with necessary args.
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            token = self.access_token,
            padding = 'max_length',
            padding_side = 'left',
            trust_remote_code = True,
        )

        # Setting seed for reproducibility.
        set_seed(manual_seed)

        # Most LLMs do not have a pad token by default.
        self.tokenizer.pad_token = self.tokenizer.eos_token


        # Loading model with necessary args.
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config = self.quant_config,
            device_map = self.device,
            token = self.access_token,
            trust_remote_code = True,
        )

        # Setting the model in evaluation mode.
        self.model.eval()


    # Model inference.
    def infer(self: Self, user_prompt: str, system_prompt: str) -> str:
        """
        Class method that performs LLM inference based on different configurations.

        Parameters
        -----------
        self: the class Object (Self).
        instruction_prompt: the user input prompt (str).
        system_prompt: the system instruction prompt (str).

        Returns
        --------
        <object>: the decoded output (str).
        """

        # Create the chat template using the system and user prompts.
        messages = [{'role': 'user', 'content': '\n\n'.join((system_prompt, user_prompt))}]

        # Apply the chat template to the model inputs.
        model_inputs = self.tokenizer.apply_chat_template(
            messages, 
            return_tensors = 'pt', 
            add_generation_prompt = True, 
            tokenize = False
        )

        # Tokenize the inputs and send them to the device.
        inputs = self.tokenizer(
            model_inputs, 
            return_tensors = 'pt', 
            padding = True
        ).to(self.device)

        # Generate the text by utilizing the input ids, 
        # attention mask and generation arguments.
        generated_ids = self.model.generate(
            inputs = inputs['input_ids'], 
            attention_mask = inputs['attention_mask'], 
            max_new_tokens = 1024,
            do_sample = False, # Equivalent to temperature = 0.0
            temperature = None,
            top_p = None,
            pad_token_id = self.tokenizer.eos_token_id,
            eos_token_id = self.tokenizer.eos_token_id,
        )

        # Decode the model output to text.
        # The tensor slicing selects only the message to the user.
        decoded = self.tokenizer.batch_decode(
            generated_ids[:, inputs['input_ids'].shape[-1]:], 
            skip_special_tokens = True
        )

        return decoded[0]
