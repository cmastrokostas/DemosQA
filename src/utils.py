import re
import json
import nltk

from statistics import mean
from typing import TypeVar

Model = TypeVar('Model')


def write_json(results: dict, output_path: str):
    """
    Utility function that saves a .json file
    
    Parameters
    ------------
    results: (dict)
    output_path: (str)
    
    Returns
    --------
    """
    with open(output_path, 'w', encoding = 'utf-8') as f:
        json.dump(results, f, ensure_ascii = False, indent = 4, separators = (',', ':'))
    return


def read_json(file_path: str) -> dict:
    """
    Utility function that reads a .json file
    
    Parameters
    ------------
    file_path: (str)
    
    Returns
    data: (dict)
    --------
    """

    with open(file_path, 'r', encoding = 'utf-8') as f:
        json_data = json.load(f)

    return json_data


def extract_letter(answer: str) -> str:
    """
    Extracts the answer letter (Α-Ω) from the provided string.

    Parameters
    -----------
    answer (str): The answer text from which the letter should be extracted.

    Returns:
    -----------
    str: The extracted letter (Α-Ω) if found, otherwise 'No match'.
    """

    # Define a regex pattern to match the letter in the expected formats

    # Search for single letters in range Α-Ω excluding the greek articles 'Ο' and 'Η'. 
    if (match := re.search(r'\b[Α-ΖΘ-ΞΠ-Ω]\b', answer)):
        return match.group(0)

    return 'No match'


def extract_letter_from_generated_answer(answer: str, possible_answers: str) -> str:
    """
    Extracts the answer letter (Α-Ω) from the generated answer.

    Parameters
    -----------
    answer (str): The answer text from which the letter should be extracted.
    possible_answers (str): A list of all the possible answers.

    Returns:
    -----------
    str: The extracted letter (Α-Ω) if found, otherwise 'No match'
    """

    # Ensure extra whitespaces are removed.
    answer = ' '.join(answer.split())

    # Separate options into a list
    options = possible_answers.split('\n\n')
    options_without_letter = [option[3:] for option in options]

    # Example Cases: "Α", "Β", "Α.", "Β:", "(Α)", "**Γ"
    if len(answer) < 4:
        if (match := re.search(r'\b[Α-Ω]\b', answer)):
            return match.group(0)

    # Example Cases: 'Α. <answer_text>', 'Β. "<answer_text>"'
    elif answer in options:
        return answer[0]

    # Example Cases: '... απάντηση είναι: Α\b', '... απάντηση είναι η Γ\b', '... Απάντηση είναι:Β\b', '...Απάντηση **Γ\b', '...απάντηση είναι (Α\b' ...
    elif (match := re.search(r'[αΑ]πάντηση( είναι( η)?)?[:.]?\s?(\*+)?[\'\"]?[\(]?\s?[Α-Ω]\b', answer)):
        return match.group(0)[-1]

    # The models sometimes list all the options and repeat the best one without explicitly mentioning it being the best answer.
    # This works even if the answer is at the end of the model's generated output.
    elif (matches := re.findall(r'\b[Α-Ω][.:\)\'\"(\*+)]', answer)):
        # Remove special character after the letter.
        matches = [match[0] for match in matches]
        letter = max(matches, key = matches.count)
        return letter

    # In this edge case the model auto-completes the question with the answer without mentioning the letter.
    else:
        for option in options_without_letter:
            if option.lower() in answer.lower():
                return options[options_without_letter.index(option)][0]

    return 'No match'


def word_tokenize(text):
    """
    Function that tokenizes texts into a list of words.
    """
    
    return nltk.RegexpTokenizer(r"[ ,;;.!?:-]+", gaps = True).tokenize(text)


def measure_token_lengths(df, label):
    """
    Function that measures and prints token lengths for a dataframe column.
    """

    return [len(word_tokenize(text)) for text in df[label]]
