from openai import OpenAI
from abc import ABC, abstractmethod
from typing import Optional
from dotenv import load_dotenv
import os
import requests
import json
from openai import OpenAI

load_dotenv()


class LLM_base(ABC):
    """
    Abstract base class for Large Language Models (LLMs).
    Subclasses must implement the `generate` method.
    """

    @abstractmethod
    def generate(self, role_prompt: str, sys_prompt: Optional[str] = None) -> str:
        """
        Generate a response based on the given role prompt and system prompt.

        Args:
            role_prompt (str): The prompt that defines the role or context for the generation.
            sys_prompt (Optional[str]): An optional system-level prompt that can guide the generation process.

        Returns:
            str: The generated text response.
        """
        raise NotImplementedError("Subclasses must implement the 'generate' method.")

    # @abstractmethod
    # def generate_messages(self, messages: list) -> str:
    #     raise NotImplementedError("Subclasses must implement the 'generate_messages' method.")


class openai_LLMs(LLM_base):
    def __init__(self, model_name: str = 'gpt-3.5-turbo'):
        self.model_name = model_name
        api_key, base_url = self.__select__(model_name)
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

    def __select__(self, model_name: str = 'gpt-3.5-turbo'):
        model_name_low = model_name.lower()

        if 'gpt' in model_name_low:
            assert model_name in ['gpt-3.5-turbo', 'text-davinci-003', 'gpt-4-turbo', 'gpt-4o',
                                  'o1-mini-2024-09-12'], f"Model must be in ['gpt-3.5-turbo', 'text-davinci-003', 'gpt-4-turbo', 'o1-mini-2024-09-12'], current model: {model_name}"
            api_key = os.getenv('OPENAI_API_KEY')
            base_url = os.getenv("OPENAI_API_BASE")

        elif 'glm' in model_name_low:
            assert model_name in ['glm-4-plus'], f"Model must be 'glm-4-plus', current model: {model_name}"
            api_key = os.getenv('GLM_API_KEY')
            base_url = os.getenv("GLM_API_BASE")

        elif 'qwen' in model_name_low:
            assert model_name in ['qwen-plus'], f"Model must be 'qwen-plus', current model: {model_name}"
            api_key = os.getenv('QWEN_API_KEY')
            base_url = os.getenv("QWEN_API_BASE")
        else:
            print(f'{model_name} is not supported yet, defaulting to chatgpt')
            self.model_name = 'gpt-3.5-turbo'
            api_key = os.getenv('OPENAI_API_KEY')
            base_url = os.getenv("OPENAI_API_BASE")

        return api_key, base_url

    def generate(self, role_prompt: str, sys_prompt: Optional[str] = None) -> str:
        if sys_prompt is not None:
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": role_prompt},
            ]
        else:
            messages = [
                {"role": "user", "content": role_prompt},
            ]
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,  # Enter the model name you want to call
                messages=messages,
            )
            answer = response.choices[0].message.content
        except Exception as e:
            print(e)
            answer = "error"
        return answer

    def generate_messages(self, messages: list) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,  # Enter the model name you want to call
                messages=messages
            )
            answer = response.choices[0].message.content
        except Exception as e:
            print(e)
            answer = "error"
        return answer


class ollama_LLMs(LLM_base):
    def __init__(self, model_name: str = 'gemma3:4b'):
        self.model_name = model_name

    def generate(self, role_prompt: str, sys_prompt: Optional[str] = None) -> str:

        if sys_prompt is None:
            prompt = role_prompt
        else:
            prompt = sys_prompt + '\n' + role_prompt

        json_data = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False
        }

        # Send POST request
        response = requests.post(
            "http://localhost:11434/api/generate",
            json=json_data
        )

        answer = json.loads(response.text)
        return answer["response"]


class Agent:
    def __init__(self, model_name):
        if model_name in ['gemma3:4b', 'qwen2.5:32b', 'deepseek-r1:7b', 'qwen3:8b']:
            self.llms = ollama_LLMs(model_name)
        elif model_name in ['gpt-3.5-turbo', 'qwen-plus', 'gpt-4o', 'glm-4-plus']:
            self.llms = openai_LLMs(model_name)
        else:
            print(f'{model_name} is not supported yet, defaulting to chatgpt')
            self.llms = openai_LLMs('gpt-3.5-turbo')

    def chat(self, role_prompt: str, sys_prompt: Optional[str] = None):
        return self.llms.generate(role_prompt, sys_prompt)