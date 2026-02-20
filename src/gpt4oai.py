from openai import OpenAI
from typing_extensions import Self
from src.config import *


class GPT4oAI:
    
    def __init__(self: Self) -> None:
        """
        Class constructor which initializes the OpenAI client and the GPT4o model.

        Parameters
        -----------
        self: the class Object (Self).
        model_name: the model path from HuggingFace (str).
        manual_seed: the model seed (int).

        Returns
        --------
        None.
        """

        # Please provide an Open AI authorization key.
        self.api_key = openai_auth_key
        self.model = 'gpt-4o-mini'
        self.client = OpenAI(api_key = self.api_key)


    def infer(self: Self, user_prompt: str) -> str:            
        """
        Class method that provides a chat completion inference for OpenAI models.

        Parameters
        -----------
        self: the class Object (Self).
        user_prompt: the user input prompt (str).

        Returns
        --------
        <object>: the decoded output (str).
        """
        response = self.client.chat.completions.create(
            model = self.model,
            temperature = 0.0,
            max_tokens = 1024,
            messages = [
                {
                    'role': 'user',
                    'content': user_prompt,
                }
            ]
        )
        return response.choices[0].message.content
