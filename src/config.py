import os

# Set huggingface and OpenAI authorization tokens.
huggingface_token = ''
openai_auth_key = ''

# Set Reddit crawling credentials.
reddit_client_id = '',
reddit_client_secret = '',
reddit_user_agent = ''

# Set the absolute base directory path of the project.
base_dir = './Reddit-QA-gr'

# Set keywords and gpt-4o mini output paths.
keywords_path = os.path.join(base_dir, 'keywords.json')
gpt_4o_path = os.path.join(base_dir, 'gpt-4o-mini')

# Set the dataset names for experiments.
datasets = [
    'DemosQA',
    'belebele_el',
    'medical_mcqa_greek',
    'truthful_qa_greek',
    'mcqa_greek_asep',
    'include'
]

# Set the labels for dataset analysis.
labels = [
    'DemosQA',
    'BELEBELE',
    'Greek Medical Multiple Choice QA',
    'Greek Truthful QA',
    'Greek ASEP MCQA',
    'INCLUDE'
]

# Set the LLM names for evaluation.
model_names = [
    'ilsp/Meltemi-7B-Instruct-v1.5',
    'ilsp/Llama-Krikri-8B-Instruct',
    'meta-llama/Llama-3.1-8B-Instruct',
    'CohereForAI/c4ai-command-r7b-12-2024',
    'mistralai/Ministral-8B-Instruct-2410',
    'mistralai/Mistral-Nemo-Instruct-2407',
    'google/gemma-2-9b-it',
    'utter-project/EuroLLM-9B-Instruct',
    'gpt-4o-mini',
    'CohereLabs/aya-expanse-8b',
    'openGPT-X/Teuken-7B-instruct-research-v0.4',
]
