import os
import pandas as pd
import random
import pathlib

from datetime import datetime, timezone
from tqdm import tqdm
from src.utils import *
from src.config import *
from datasets import load_dataset


def process_greekreddit() -> list:
    """
    Function that searches for QA questions in the GreekReddit dataset.

    Parameters
    -----------

    Returns
    ids: A list of ids pointing to candidate QA posts. (list)
    --------
    """
    greek_reddit = load_dataset('IMISLab/GreekReddit', split = 'all')
    ids, unwanted_ids = [], []

    for i in range(len(greek_reddit)):
        if "r/greece" in greek_reddit[i]['url'] and (';' in greek_reddit[i]['title'] or '?' in greek_reddit[i]['title']):
            unwanted_ids.append(greek_reddit[i]['id'])

        if "r/greece" in greek_reddit[i]['url'] and (';' in greek_reddit[i]['text'] or '?' in greek_reddit[i]['text']) and greek_reddit[i]['id'] not in unwanted_ids:
            ids.append(greek_reddit[i]['id'])

    print(len(unwanted_ids))
    print(len(ids))

    return ids


def create_csv_dataset():
    """
    Function that processes the crawled .json files and converts them to a .csv dataset.

    Parameters
    -----------

    Returns
    --------

    """

    # Make a list of all the files to be processed.
    files_dir = 'json_data\\all-manually-labelled-files'
    files = os.listdir(files_dir)

    # Create an empty dataframe with the desired column labels.
    df = pd.DataFrame(columns = ['id', 'question', 'answers', 'best_answer', 'best_answer_index', 'date'])

    # Iterate through the files.
    for file in tqdm(files, desc = 'Processing Files...'):

        # Load the data from each .json file.
        json_data = read_json(os.path.join(files_dir, file))

        # Get the top voted answer, without adding an index to it.
        best_answer = ' '.join(json_data['top_comments']['0']['answer'].split())

        # Get the timestamp of each post and transform it to a date format.
        date = datetime.fromtimestamp(json_data['timestamp']).replace(tzinfo = timezone.utc).strftime("%m/%d/%Y")

        # Transform the 'top_comments' to a list, randomize its order and transform it back to dictionary format.
        shuffled_answers = list(json_data['top_comments'].items())
        random.shuffle(shuffled_answers)
        shuffled_answers = dict(shuffled_answers)

        # Iterate through the randomly shuffled answers, assign an index in the beggining of each one and convert them to a single string format.
        answers = ''
        for ans, j in zip(shuffled_answers, ['Α', 'Β', 'Γ', 'Δ']):

            # Remove extra whitespaces from each candidate answer.
            processed_answer = ' '.join(shuffled_answers[ans]['answer'].split())

            if j != 'Δ':
                answers += f'{j}. "{processed_answer}"\n\n'
            else:
                answers += f'{j}. "{processed_answer}"'

            # Get the top voted answer's index.
            if ans == '0':
                best_answer_index = j

        # Create a new dataframe row for each file and add it to the overall dataframe.
        title = ' '.join(json_data['title'].split())
        question = ' '.join(json_data['question'].split())
        new_row = pd.DataFrame({'id': [json_data['id']], 'question': [' '.join([title, question])], 'answers' : [answers] , 'best_answer': [best_answer], 'best_answer_index': [best_answer_index], 'date': [date]})
        df =  pd.concat([df, new_row], ignore_index = True)

    # Export the final dataframe to a .csv file.
    df.to_csv('DemosQA.csv', encoding = 'utf-8', index = False)
    return


def process_truthful_qa():
    """
    Function that loads the Truthful QA Greek dataset, processes it and transforms it to the proper format.

    Parameters
    -----------

    Returns
    --------
    """

    # Load the dataset and apply desired transformations.
    truthful_qa = load_dataset('ilsp/truthful_qa_greek', data_dir = 'multiple_choice', split = 'all')
    truthful_qa = truthful_qa.map(remove_columns = [
        'mc2_targets',
        'question_en',
        'mc1_targets_en',
        'mc2_targets_en',
        'question_mt',
        'mc1_targets_mt',
        'mc2_targets_mt'
    ])

    truthful_qa = truthful_qa.rename_column('mc1_targets', 'answers')
    truthful_qa = truthful_qa.map(lambda row: {'best_answer_index': ''})
    truthful_qa = truthful_qa.map(lambda row: {'best_answer': ''})
    ids = [i for i in range(len(truthful_qa))]
    truthful_qa = truthful_qa.add_column('id', ids)
    truthful_qa = truthful_qa.map(process_truthful_qa_rows)

    truthful_qa.to_csv('truthful_qa_greek.csv')

    return


def process_truthful_qa_rows(row: pd.Series) -> pd.Series:
    """
    Function designed to transform each row of the Truthful QA Greek dataset.

    Parameters
    -----------
    row: A row of the original dataset. (pd.Series)

    Returns
    --------
    row: A transformed row of the dataset in the desired format. (pd.Series)
    """

    # Get a list of the candidate answers and a list of labels where 1 indicates the correct answer.
    answers = row['answers']['choices']
    labels = row['answers']['labels']

    # Identify the correct answer
    best_answer = answers[labels.index(1)]

    # Randomize answers order.
    random.shuffle(answers)

    # Iterate through the randomly shuffled answers, assign an index in the beggining of each one and convert them to a single string format.
    answers_column_text = ''

    # Exclude the greek article 'Η' from candidate indexes
    letters = 'ΑΒΓΔΕΖΘΙΚΛΜΝ'

    for ans, j in zip(answers, letters):

        # Remove extra whitespaces from each candidate answer.
        processed_answer = ' '.join(ans.split())
        answers_column_text += f'{j}. "{processed_answer}"\n\n'

        # Get the top voted answer's index.
        if ans == best_answer:
            best_answer_index = j

    # Remove the '\n\n' from the end of the final answer option.
    answers_column_text = answers_column_text[:-2]

    # Assign the properly formated values to the corresponding columns.
    row['answers'] = answers_column_text
    row['best_answer'] = best_answer
    row['best_answer_index'] = best_answer_index

    return row


def process_medical_mcqa_greek():
    """
    Function that loads the Medical MCQA dataset, processes it and transforms it to the proper format.

    Parameters
    -----------

    Returns
    --------
    """
    # Load the dataset and apply desired transformations.
    medical_mcqa_greek = load_dataset('ilsp/medical_mcqa_greek', split = 'validation')
    medical_mcqa_greek = medical_mcqa_greek.map(remove_columns = ['multiple_choice_scores', 'subject'])
    medical_mcqa_greek = medical_mcqa_greek.rename_column('inputs', 'question')
    medical_mcqa_greek = medical_mcqa_greek.rename_column('multiple_choice_targets', 'answers')
    medical_mcqa_greek = medical_mcqa_greek.rename_column('targets', 'best_answer')
    medical_mcqa_greek = medical_mcqa_greek.rename_column('idx', 'id')
    medical_mcqa_greek = medical_mcqa_greek.map(lambda row: {'best_answer_index': ''})
    medical_mcqa_greek = medical_mcqa_greek.map(process_medical_mcqa_greek_rows)

    medical_mcqa_greek.to_csv('medical_mcqa_greek.csv')
    return


def process_medical_mcqa_greek_rows(row: pd.Series) -> pd.Series:
    """
    Function designed to transform each row of the Medical MCQA Greek dataset.

    Parameters
    -----------
    row: A row of the original dataset. (pd.Series)

    Returns
    --------
    row: A transformed row of the dataset in the desired format. (pd.Series)
    """
    best_answer = row['best_answer']
    row['best_answer_index'] = extract_letter(best_answer[0])
    row['best_answer'] = row['best_answer'][0][2:]
    row['answers'] = '\n\n'.join(row['answers'])

    return row


def process_belebele_el():
    """
    Function that loads the greek subset of the belebele dataset, processes it and transforms it to the proper format.

    Parameters
    -----------

    Returns
    --------
    """
    belebele_el = load_dataset('facebook/belebele', data_files = 'data/ell_Grek.jsonl', split = 'train')
    belebele_el = belebele_el.map(remove_columns = ['question_number', 'dialect', 'ds', 'link'])
    belebele_el = belebele_el.rename_column('correct_answer_num', 'best_answer_index')
    belebele_el = belebele_el.map(lambda row: {'best_answer': ''})
    belebele_el = belebele_el.map(lambda row: {'answers': ''})
    ids = [i for i in range(len(belebele_el))]
    belebele_el = belebele_el.add_column('id', ids)
    belebele_el = belebele_el.map(process_belebele_el_rows)
    belebele_el = belebele_el.map(remove_columns = ['mc_answer1', 'mc_answer2', 'mc_answer3', 'mc_answer4'])

    belebele_el.to_csv('belebele_el.csv')

    return


def process_belebele_el_rows(row: pd.Series) -> pd.Series:
    """
    Function designed to transform each row of the belebele dataset.

    Parameters
    -----------
    row: A row of the original dataset. (pd.Series)

    Returns
    --------
    row: A transformed row of the dataset in the desired format. (pd.Series)
    """

    best_answer_column = f"mc_answer{int(row['best_answer_index'])}"
    row['best_answer'] = row[best_answer_column]
    row['best_answer_index'] = 'ΑΒΓΔ'[int(row['best_answer_index'])-1]
    row['answers'] = (
        f"Α. {row['mc_answer1']}\n\n"
        f"Β. {row['mc_answer2']}\n\n"
        f"Γ. {row['mc_answer3']}\n\n"
        f"Δ. {row['mc_answer4']}"
    )

    return row


def process_gpt4o_mini_outputs(dataset: str):
    """
    Function which preprocesses the csv files and merges them in a single csv file.
    """

    # We use three strategies.
    strategies = ['zero-shot-instruction', 'zero-shot-role', 'CoT'] 

    for strategy in strategies:

        # Construct the input path.
        path = pathlib.Path(os.path.join(gpt_4o_path, dataset, strategy))

        if path.is_dir():
            # Find all .csv files and their assosiated paths.
            csv_paths = [
                p.absolute()
                for p in path.iterdir()
                if p.is_file() and p.suffix == '.csv'
            ]
            
            # Append all dataframes to a list.
            df_list = []

            for csv_path in tqdm(csv_paths, desc = 'Preprocessing dataset...'):
                row = pd.read_csv(csv_path, index_col = False)
                processed_row = pd.DataFrame(
                    zip(row['id'], row['generated_answer'], row['correct_answer']),
                    columns = ['id', 'generated_answer', 'correct_answer']
                )
                df_list.append(processed_row)

            # Make a new dataframe which combines the text from all processed dataframes.
            df = pd.concat(df_list, axis = 0, join = 'outer')

            # Save the processed dataframe into a .csv dataset.
            df.to_csv(os.path.join(os.getcwd(), dataset, f'gpt-4o-mini-{strategy}.csv'), encoding = 'utf-8', index = False)

    return


def process_mcqa_greek_asep():
    """
    Function that loads the MCQA Greek ASEP dataset, processes it and transforms it to the proper format.

    Parameters
    -----------

    Returns
    --------
    """

    # Load the dataset and apply desired transformations.
    mcqa_greek_asep = load_dataset('ilsp/mcqa_greek_asep', split = 'default')
    mcqa_greek_asep = mcqa_greek_asep.map(remove_columns = ['subject'])
    mcqa_greek_asep = mcqa_greek_asep.rename_column('choices', 'answers')
    mcqa_greek_asep = mcqa_greek_asep.rename_column('answer_text', 'best_answer')
    mcqa_greek_asep = mcqa_greek_asep.rename_column('answer', 'best_answer_index')
    mcqa_greek_asep = mcqa_greek_asep.map(process_mcqa_greek_asep_rows)

    mcqa_greek_asep.to_csv('mcqa_greek_asep.csv')
    return


def process_mcqa_greek_asep_rows(row: pd.Series) -> pd.Series:
    """
    Function designed to transform each row of the MCQA Greek ASEP dataset.

    Parameters
    -----------
    row: A row of the original dataset. (pd.Series)

    Returns
    --------
    row: A transformed row of the dataset in the desired format. (pd.Series)
    """

    row['best_answer'] = row['best_answer'][2:]
    for i, answer in enumerate(row['answers']):
        row['answers'][i] = 'ΑΒΓΔ'[i] + answer[1:]
    
    row['answers'] = '\n\n'.join(row['answers'])
    row['best_answer_index'] = 'ΑΒΓΔ'[row['best_answer_index']]
    row['id'] = row['id'].replace('.', '-').replace('/', '-')

    return row


def process_include():
    """
    Function that loads the greek subset of the belebele dataset, processes it and transforms it to the proper format.

    Parameters
    -----------

    Returns
    --------
    """

    include = load_dataset('CohereLabs/include-base-44', 'Greek', split = 'test')
    include = include.map(remove_columns = ['language', 'country', 'domain', 'subject', 'regional_feature', 'level'])
    include = include.rename_column('answer', 'best_answer_index')
    include = include.map(lambda row: {'best_answer': ''})
    include = include.map(lambda row: {'answers': ''})
    ids = [i for i in range(len(include))]
    include = include.add_column('id', ids)
    include = include.map(process_include_rows)
    include = include.map(remove_columns = ['option_a', 'option_b', 'option_c', 'option_d'])

    include.to_csv('include.csv')

    return


def process_include_rows(row: pd.Series) -> pd.Series:
    """
    Function designed to transform each row of the belebele dataset.

    Parameters
    -----------
    row: A row of the original dataset. (pd.Series)

    Returns
    --------
    row: A transformed row of the dataset in the desired format. (pd.Series)
    """

    best_answer_column = f"option_{'abcd'[row['best_answer_index']]}"
    row['best_answer'] = row[best_answer_column]
    row['best_answer_index'] = 'ΑΒΓΔ'[int(row['best_answer_index'])]
    row['answers'] = (
        f"Α. {row['option_a']}\n\n"
        f"Β. {row['option_b']}\n\n"
        f"Γ. {row['option_c']}\n\n"
        f"Δ. {row['option_d']}"
    )

    return row
