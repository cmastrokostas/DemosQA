import os
import pandas as pd
import pathlib

from src.config import *
from src.gpt4oai import *
from src.process import *
from src.llms import *
from tqdm import tqdm
from sklearn.metrics import accuracy_score
from src.utils import *


def calculate_accuracy_score(model_strategy: str, original_dataset: pd.DataFrame, generated_dataset: pd.DataFrame):
    """
    Function that searches for QA questions in the GreekReddit dataset.

    Parameters
    -----------
    model_strategy: The name of the model and strategy combination to be evaluated.

    Returns
    --------
    """

    y_pred = [
        extract_letter_from_generated_answer(answer, options)
            for answer, options in zip(generated_dataset['generated_answer'], original_dataset['answers'])
    ]

    y_true = generated_dataset['correct_answer'].to_list()

    accuracy = accuracy_score(y_true, y_pred)
    print(f'{model_strategy}: ', round(accuracy * 100, 2))
    return


def generate_mc_answers(base_dir: str, dataset: pd.DataFrame, dataset_name: str, model_name: str) -> pd.DataFrame:
    """
    Function that selects the best answers to the dataset's questions in order to .
    This function is aboout the multiple choice QA experiments.

    Parameters
    -----------
    base_dir: The base directory path.
    dataset: The QA dataset to be evaluated.
    dataset_name: The name of dataset to be evaluated.
    model_name: The name of the model to be evalated.

    Returns
    --------
    generated_answers: A dataset containing the LLM's answers.
    """

    # Load the model object.
    if model_name == 'gpt-4o-mini':
        model = GPT4oAI()
    else:
        model = LLM(model_name, 42)


    system_prompts = {
        'zero-shot-instruction': (
            'Διάλεξε την καλύτερη απάντηση στην παρακάτω ερώτηση και απάντησε μόνο με το γράμμα (Α, Β, Γ ή Δ).'
        ),
        'zero-shot-role': (
            'Είσαι ένα γλωσσικό μοντέλο για την ελληνική γλώσσα. '
            'Επίλεξε μόνο την καλύτερη απάντηση από τις διαθέσιμες απαντήσεις στην παρακάτω ερώτηση. '
            'Γράψε το κείμενο της επιλεγμένης απάντησης.'
        ),
        'CoT': (
            'Είσαι ένα γλωσσικό μοντέλο για την ελληνική γλώσσα. '
            'Επίλεξε μόνο την καλύτερη απάντηση από τις διαθέσιμες απαντήσεις στην παρακάτω ερώτηση. '
            'Γράψε το κείμενο της επιλεγμένης απάντησης. '
            'Παρακαλώ σκέψου βήμα προς βήμα.'
        )
    }

    for strategy_name, system_prompt in system_prompts.items():

        # Create an empty list to store the generated answers.
        output_list = []

        for i in tqdm(range(len(dataset)), desc = 'Generating responses'):
            row = dataset.iloc[i]
            question = row['question']
            answers = row['answers']
            best_answer_index = row.best_answer_index

            # Zero-shot and CoT user prompt construction.
            if dataset_name == 'belebele_el':
                passage = row['flores_passage']
                user_prompt = (
                    f'Απόσπασμα: {passage}\n\n'
                    f'Ερώτηση: {question}\n\n'
                    f'Διαθέσιμες Απαντήσεις:\n{answers}'
                )
            else:
                user_prompt = (
                    f'Ερώτηση: {question}\n\n'
                    f'Διαθέσιμες Απαντήσεις:\n{answers}'
                )

            if model_name == 'gpt-4o-mini':
                if f"{row['id']}.csv" not in os.listdir(gpt_4o_path):
                    output = model.infer('\n\n'.join((system_prompt, user_prompt)))
                else: output = ''
            else:
                output = model.infer(system_prompt, user_prompt)

            # Store the generated answer along with the original post id to a new dataset entry.
            new_row = {'id': row.id, 'generated_answer': output, 'correct_answer': best_answer_index}

            if model_name == 'gpt-4o-mini':
                gpt4_dataset = pd.DataFrame([new_row])
                gpt4_save_dir = os.path.join(gpt_4o_path, dataset_name, strategy_name)
                pathlib.Path(gpt4_save_dir).mkdir(exist_ok = True)
                gpt4_dataset.to_csv(os.path.join(gpt4_save_dir, f"{new_row['id']}.csv"), encoding = 'utf-8', index = False)

            else:
                output_list.append(new_row)

        generated_answers = pd.DataFrame(output_list)

        # We save each output from gpt-4o-mini as a separate .csv file. We join all these files in a single .csv later.
        if model_name == 'gpt-4o-mini':
            continue
        else:
            # Export the final dataframe to a .csv file.
            generated_answers.to_csv(os.path.join(base_dir, dataset_name, f'{model_name.split("/")[-1]}-{strategy_name}.csv'), encoding = 'utf-8', index = False)

    return


def run_mc_experiments():
    """
    Function that runs the evaluation experiments for the multiple choice QA task.

    Parameters
    -----------
    Returns
    --------
    """

    for dataset_name in datasets:

        print('\n', dataset_name, '\n')
        
        # Make the generated outputs folder if it does not already exists.
        pathlib.Path(os.path.join(base_dir, dataset_name)).mkdir(exist_ok = True)

        original_dataset = pd.read_csv(os.path.join(base_dir, f'{dataset_name}.csv'), index_col = False)

        # Construct the input path.
        path = pathlib.Path(os.path.join(base_dir, dataset_name))

        # Generate the outputs for all models as .csv files for this dataset.
        for model_name in model_names:

            #Iterate through the dataset to choose the best answer for each question for each prompting strategy.
            generate_mc_answers(base_dir, original_dataset, dataset_name, model_name)

        process_gpt4o_mini_outputs(dataset_name)

        # Find all .csv files and their assosiated paths.
        csv_paths = [
            p.absolute()
            for p in path.iterdir()
            if p.is_file() and p.suffix == '.csv'
        ]

        # Evaluate all generated .csv files for this dataset.
        for csv_path in csv_paths:
            # Read the generated dataset.
            generated_dataset = pd.read_csv(csv_path, index_col = False)

            # Extract the model-strategy combination from the path. Remove the .csv suffix.
            model_strategy = pathlib.Path(csv_path).name[:-4]

            # Calculate the accuracy score for each model
            calculate_accuracy_score(model_strategy, original_dataset, generated_dataset)

    return
