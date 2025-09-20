import json
from datetime import datetime
import pandas as pd
import re
import openpyxl
import chardet
import requests
from fuzzywuzzy import fuzz, process
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
import tiktoken
import nltk
import time
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier


def count_tokens(text, model_name="gpt-3.5-turbo", debug=False):
    """
    Count the number of tokens in a given text string without using the OpenAI API.
    
    This function tries three methods in the following order:
    1. tiktoken (preferred): Accurate token counting similar to the OpenAI API.
    2. nltk: Token counting using the Natural Language Toolkit library.
    3. split: Simple whitespace-based token counting as a fallback.
    
    Usage:
    ------
    text = "Your text here"
    result = count_tokens(text, model_name="gpt-3.5-turbo", debug=True)
    print(result)
    Required libraries:
    -------------------
    - tiktoken: Install with 'pip install tiktoken'
    - nltk: Install with 'pip install nltk'
    Parameters:
    -----------
    text : str
        The text string for which you want to count tokens.
    model_name : str, optional
        The OpenAI model for which you want to count tokens (default: "gpt-3.5-turbo").
    debug : bool, optional
        Set to True to print error messages (default: False).
    Returns:
    --------
    result : dict
        A dictionary containing the number of tokens and the method used for counting.
    """

    # text may be a list of dictionaries. If so, each dictionary has a "content" key. Extract the text from each dictionary and
    # concatenate it into a single string.
    if isinstance(text, list):
        text = " ".join([item["content"] for item in text])

    # Try using tiktoken
    try:
        encoding = tiktoken.encoding_for_model(model_name)
        num_tokens = len(encoding.encode(text))
        return num_tokens
    except Exception as e:
        if debug:
            print(f"Error using tiktoken: {e}")
        pass

    # Try using nltk
    try:
        nltk.download("punkt")
        tokens = nltk.word_tokenize(text)
        return len(tokens)
    except Exception as e:
        if debug:
            print(f"Error using nltk: {e}")
        pass

    # If nltk and tiktoken fail, use a simple split-based method
    tokens = text.split()
    return len(tokens)


# Import Universal Sentence Encoder functions

# Load API_KEY from OPENAI_API_KEY.txt
with open("OPENAI_API_KEY.txt", "r") as f:
    API_KEY = f.read().strip()

API_ENDPOINT = "https://api.openai.com/v1/chat/completions"


def generate_chat_completion(messages, model_name="gpt-4", temperature=0, max_tokens=None):

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    }

    data = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
    }

    if max_tokens is not None:
        data["max_tokens"] = max_tokens

    response = requests.post(API_ENDPOINT, headers=headers, data=json.dumps(data))

    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"]
    elif response.status_code == 429:
        # Rate limit exceeded. Print message and wait 30 seconds before trying again.
        print(f"Error {response.status_code}: {response.text}Waiting 30 seconds...")
        time.sleep(30)
        return None
    else:
        print(f"Error {response.status_code}: {response.text}")
        return None

# This function will evaluate a single paragraph using API calls to GPT-4, asking whether a particular canon is present in the text or not.
#  This function does so using chain-of-thought prompting
def apply_one_canon_to_passage_cot(paragraph, canon_name, canon_description, model_name="gpt-4", few_shot_messages = None):

    lower_case_canon_name = canon_name.lower()

    query_string = "Q: You are attempting to identify whether a passage from a Supreme Court opinion includes an application of the '" + canon_name + "', a canon of construction used by judges. "
    query_string += canon_description
    query_string += "\n\nHere is the passage from a Supreme Court opinion:\n\n"
    query_string += paragraph
    query_string += f"\n\nIdentify whether the " + canon_name + " appears in the passage from the Supreme Court opinion, whether it was used with approval or mentioned but not applied.\n\nA: Let's think step by step."

    print(query_string)


    messages = [
        {"role": "system",
         "content": "You are an experienced law professor evaluating court cases."},
        {"role": "user", "content": query_string}
    ]

    response_text = None

    while response_text is None:
        response_text = generate_chat_completion(messages, model_name=model_name) 
        if response_text is None:
            time.sleep(10)

    messages.append({"role": "assistant", "content": response_text})

    print(response_text)

    follow_up_query = "Based on your prior response, determine whether the " + canon_name + " was either used with approval or mentioned but not applied. Begin your answer with either 'yes' or 'no'. If the answer is yes, quote the specific sentences where the canon appeared. If the answer is no, do not provide further explanation."

    messages.append({"role": "user", "content": follow_up_query})

    for message in messages:
        print(message)

    response_text = None

    while response_text is None:
        response_text = generate_chat_completion(messages, model_name=model_name) 
        if response_text is None:
            time.sleep(10)

    print(response_text)

    return response_text

# This function will evaluate a single paragraph using API calls to GPT-4, determining which 
# canon is most similar to the paragraph. It will return the canon that is most similar to the paragraph.
def apply_one_canon_to_passage(paragraph, canon_name, canon_description, model_name="gpt-4", few_shot_messages = None):

    lower_case_canon_name = canon_name.lower()

    query_string = "You are attempting to identify whether a passage from a Supreme Court opinion includes an application of the '" + canon_name + "', a canon of construction used by judges. "
    query_string += canon_description
    query_string += "\n\nHere is the passage from a Supreme Court opinion:\n\n"
    query_string += paragraph
    query_string += f"\n\nIdentify whether the " + canon_name + " appears in the passage from the Supreme Court opinion. Begin your answer with either 'yes' or 'no'. If the answer is yes, indicate whether the " + canon_name + " was used with approval or mentioned but not applied, and quote the specific sentences where the canon appeared. If the answer is no, do not provide further explanation."

    messages = [
        {"role": "system",
         "content": "You are an experienced law professor evaluating court cases."}
    ]

    # If we have a few-shot example, add it to the messages
    if few_shot_messages is not None:
        messages.extend(few_shot_messages)

    # Then add the query string to messages
    messages.append({"role": "user", "content": query_string})

    response_text = None

    print(messages)

    while response_text is None:
        response_text = generate_chat_completion(messages, model_name=model_name) 
        if response_text is None:
            time.sleep(10)

    print(response_text)

    return response_text

def load_case_data(file_path = r'gdrive/My Drive/Computational/us_opinions.jsonl'):

    # Create a dictionary to store the cases
    cases = {}

    with open(file_path, 'r') as file:
        for line in file:
            # Parse each line as a JSON object
            data = json.loads(line)

            # Extract the required information
            casebody_opinions_text = [opinion['text'] for opinion in data['casebody']['data']['opinions']]
            citations = [citation['cite'] for citation in data['citations'] if ('S. Ct.' in citation['cite'] or
                                                                                'S.Ct.' in citation['cite'])]
            name = data['name']
            name_abbreviation = data['name_abbreviation']
            decision_date = data['decision_date']

            # Check the format of the date and parse it accordingly
            if '-' in decision_date:
                decision_date_parts = decision_date.split('-')
                if len(decision_date_parts) == 3:
                    # Date is in the format 'yyyy-mm-dd'
                    decision_year = datetime.strptime(decision_date, '%Y-%m-%d').year
                elif len(decision_date_parts) == 2:
                    # Date is in the format 'yyyy-mm'
                    decision_year = datetime.strptime(decision_date, '%Y-%m').year
                else:
                    # Date is in a different format
                    decision_year = None
            else:
                # Date is in a different format
                decision_year = None

            # If there are citations containing 'S. Ct.', add the case to the dictionary
            for citation in citations:
                cases[citation] = {
                    "Casebody Opinions Text": casebody_opinions_text,
                    "Name": name,
                    "Name Abbreviation": name_abbreviation,
                    "Decision Date": decision_date,
                    "Decision Year": decision_year
                }

    # Print the cases dictionary
    #for citation, case in cases.items():
    #    print(f"Citation: {citation}")
    #    print(f"Case: {case}")
    #    print("\n-----------------------------\n")

    # Replace "S.Ct." with "S. Ct." in the keys of cases dictionary
    cases = {key.replace('S.Ct.', 'S. Ct.'): value for key, value in cases.items()}

    return cases

# This function will load the Mendelson quote list and match it against Supreme Court cases. 
# It will save a dataframe containing this information to an Excel and JSON file and then it will
# Return the dataframe.

def load_quote_list(load_from_file=False):

    if load_from_file:
        # Load canon_df from the JSON file
        file_path = r'gdrive/My Drive/Computational/canon_quotes_with_case_info.json'
        canon_df = pd.read_json(file_path, orient='records')
        return canon_df

    # Load U.S. Reports
    cases = load_case_data(file_path = r'gdrive/My Drive/Computational/us_opinions.jsonl')
    # Load West Supreme Court Reporter
    s_ct_cases = load_case_data(file_path = r'gdrive/My Drive/Computational/s_ct_opinions.jsonl')
    # Load L. Ed. 2d Opinions
    l_ed_2d_cases = load_case_data(file_path = r'gdrive/My Drive/Computational/l_ed_2d_opinions.jsonl')

    # Merge the two dictionaries
    cases.update(l_ed_2d_cases)
    cases.update(s_ct_cases)

    # Load the canon quote list
    file_path = r'gdrive/My Drive/Computational/mendelson_quote_list.csv'
    with open(file_path, 'rb') as f:
        result = chardet.detect(f.read())  # or readline if the file is large

    canon_df = pd.read_csv(file_path, encoding=result['encoding'])


    # Replace "S.Ct." with "S. Ct.", remove the year in brackets and trailing " .", and leading/trailing whitespace from the CaseCitation column
    canon_df['CaseCitation'] = canon_df['CaseCitation'].apply(lambda x: re.sub(r'\(.*\)', '', x.replace('S.Ct.', 'S. Ct.')).strip().rstrip(' .'))
    # Remove any "," characters from the CaseCitation column
    canon_df['CaseCitation'] = canon_df['CaseCitation'].apply(lambda x: x.replace(',', ''))
    # Remove any instances of "2007)" from the CaseCitation column
    canon_df['CaseCitation'] = canon_df['CaseCitation'].apply(lambda x: x.replace('2007)', ''))
    # Remove any leading or trailing whitespace from the CaseCitation column
    canon_df['CaseCitation'] = canon_df['CaseCitation'].apply(lambda x: x.strip())

    # Initialize a counter for the number of matches
    match_count = 0

    # Initialize a list to store the rows for which there is no match
    no_match_rows = []

    # Iterate over each row in the DataFrame
    for index, row in canon_df.iterrows():
        # Match the cleaned CaseCitation with the keys in the cases dictionary
        case_citation = row['CaseCitation']
        if case_citation in cases:
            match_count += 1
            # If there's a match, add the case information to the DataFrame
            canon_df.loc[index, 'Casebody Opinions Text'] = ' '.join(cases[case_citation]['Casebody Opinions Text'])
        else:
            no_match_rows.append((index, row.to_dict()))

    # Print the rows for which there is no match
    print("\n-----------------------------\n")
    print("Rows for which there is no match:")
    for index, row in no_match_rows:
        print(f"No match found for citation {row['CaseCitation']}")
        print(f"Row {index}:", row)
        print("\n-----------------------------\n")

    # Calculate and print the percentage of rows for which there is a match
    match_percentage = (match_count / len(canon_df)) * 100
    print(f"Percentage of rows for which there is a match: {match_percentage}%")

    # Rename the column "Casebody Opinions Text" to "opinion_text"
    canon_df.rename(columns={'Casebody Opinions Text': 'opinion_text'}, inplace=True)

    # Rename the column "Quote" to "quote"
    canon_df.rename(columns={'Quote': 'quote'}, inplace=True)


    # Save the DataFrame to an Excel file
    file_path = r'gdrive/My Drive/Computational/canon_quotes_with_case_info.xlsx'
    canon_df.to_excel(file_path, index=False)

    # Save the DataFrame to a JSON file
    file_path = r'gdrive/My Drive/Computational/canon_quotes_with_case_info.json'
    canon_df.to_json(file_path, orient='records')

    return canon_df


# Apply the find_quote_passage function to each row in canon_df
def find_quote_passage(row):
    # Get the quote
    quote = row['quote']
    print(quote)
    # Get the opinion text
    opinion_text = row['opinion_text']

    # If the opinion_text is None, return None
    if pd.isnull(opinion_text):
        return None

    # Convert opinion_text to list of strings, where each string is a substring of opinion_text with an equal number of characters to quote
    opinion_lines = [opinion_text[i:i+len(quote)] for i in range(len(opinion_text) - len(quote) + 1)]

    # Use fuzzywuzzy to find the passage in the opinion text that best matches the quote
    best_match, score = process.extractOne(quote, opinion_lines)

    # Print the best match and the similarity score
    print(f"Best match: {best_match}, score: {score}")

    return (best_match, score)


# Use sentence_transformers to find the passage in the opinion text that best matches the quote
def find_quote_passage_bert(row):

    
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('bert-base-nli-mean-tokens')

    # Get the quote
    quote = row['quote']
    print(quote)
    # Get the opinion text
    opinion_text = row['opinion_text']

    # If the opinion_text is None, return None
    if pd.isnull(opinion_text):
        return None

    # Convert opinion_text to list of strings (one string per paragraph)
    opinion_lines = opinion_text.split('\n')

    paragraph_embeddings = model.encode(opinion_lines)
    
    # Encode the quote
    quote_embedding = model.encode(quote)

    # Iterate through the paragraph embeddings and calculate the cosine similarity of each with the quote embedding
    similarity_scores = []
    for passage_embedding in paragraph_embeddings:
        similarity_scores.append(cosine_similarity([quote_embedding], [passage_embedding])[0][0])
    
    # Find the index of the passage with the highest similarity score
    best_match_index = np.argmax(similarity_scores)

    # Get the passage with the highest similarity score
    best_match = opinion_lines[best_match_index]

    # Get the highest similarity score
    score = similarity_scores[best_match_index]

    # Print the best match and the similarity score
    print(f"Best match: {best_match}, score: {score}")

    # Return the passage with the highest similarity score and the similarity score
    return (best_match, score)

def analyze_one_canon(cot = False):
    canon_df = load_quote_list(load_from_file=True)

    # load canon_quotes_with_case_info_and_best_match_bert.json into a DataFrame
    file_path = r'gdrive/My Drive/Computational/canon_quotes_with_case_info_and_best_match_bert.json'
    canons_with_best_match_df = pd.read_json(file_path, orient='records')

    # Load canon_list.xlsx (which contains descriptions of canons) into a DataFrame
    file_path = r'gdrive/My Drive/Computational/canon_list.xlsx'
    canon_description_df = pd.read_excel(file_path)

    # Find which values in the "Canon" column are most common and print the top 5
    print(canon_df['Canon'].value_counts().head(5))

    # Set which canon we'll be analyzing
    canon_name = 'Rule against surplusage'

    # Get the rows from canon_df where "Canon" is a specific canon
    one_canon_df = canons_with_best_match_df[canons_with_best_match_df['Canon'] == canon_name]

    # Exclude rows from one_canon_df if similarity_score is less than .9
    one_canon_df = one_canon_df[one_canon_df['similarity_score'] >= .9]

    # Get canon_description for relevant canon from canon_description_df
    canon_description = canon_description_df[canon_description_df['canon'] == canon_name].iloc[0]['description']

    # Create gpt_analysis column in one_canon_df
    one_canon_df['gpt_analysis'] = None

    # For each row in one_canon_df:
    #   Apply the apply_one_canon_to_passage function to the "best_match" column
    #   Save the result to the "gpt_analysis" column
    for index, row in one_canon_df.iterrows():
        if cot == False:
            one_canon_df.at[index, 'gpt_analysis'] = apply_one_canon_to_passage(row['best_match'], canon_name, canon_description)
        else:
            one_canon_df.at[index, 'gpt_analysis'] = apply_one_canon_to_passage_cot(row['best_match'], canon_name, canon_description)

        # Save the DataFrame to a JSON file
        file_path = r'gdrive/My Drive/Computational/one_canon_with_gpt_analysis.json'
        one_canon_df.to_json(file_path, orient='records')

        # Save the DataFrame to an Excel file
        file_path = r'gdrive/My Drive/Computational/one_canon_with_gpt_analysis.xlsx'
        one_canon_df.to_excel(file_path, index=False)

# This function will process a single opinion, paragraph by paragraph, to see whether a particular canon was invoked.
def gpt_single_opinion_single_canon_by_paragraph(opinion_text, canon_name, canon_description, cot = False):
    # If the opinion_text is None, return None
    if pd.isnull(opinion_text):
        return None

    # Convert opinion_text to list of strings (one string per paragraph)
    opinion_lines = opinion_text.split('\n')

    # Remove empty or short paragraphs
    opinion_lines = [line for line in opinion_lines if len(line) > 50]

    # Create a list to hold the results
    results = []

    # For each paragraph in opinion_lines:
    for paragraph in opinion_lines:
        # Get the GPT analysis of the paragraph
        if cot == False:
            gpt_analysis = apply_one_canon_to_passage(paragraph, canon_name, canon_description)
        else:
            gpt_analysis = apply_one_canon_to_passage_cot(paragraph, canon_name, canon_description)

        # If the GPT analysis is not None, add it to the results list
        if gpt_analysis is not None:
            results.append(gpt_analysis)

    # If the results list is empty, return None
    if len(results) == 0:
        return None

    # Return the results list
    return results

# chunk_text will take a string and break it into chunks of maximum token size = token_limit
# The end of each chunk will be the end of a paragraph, if possible.
def chunk_text(text, token_limit):
    # Split the text into paragraphs
    paragraphs = text.split('\n')

    # Create a list to hold the chunks
    chunks = []

    # Create a string to hold the current chunk
    current_chunk = ''

    # For each paragraph in paragraphs:
    for paragraph in paragraphs:
        # If the current chunk is empty:
        if current_chunk == '':
            # Add the paragraph to the current chunk
            current_chunk = paragraph
        # Otherwise:
        else:
            # Add a newline and the paragraph to the current chunk
            current_chunk = current_chunk + '\n' + paragraph

        # If the current chunk is longer than the token limit:
        if count_tokens(current_chunk) > token_limit:
            # Add the current chunk to the chunks list
            chunks.append(current_chunk)

            # Set the current chunk to empty
            current_chunk = ''

    # If the current chunk is not empty, add it to the chunks list
    if current_chunk != '':
        chunks.append(current_chunk)

    # Return the chunks list
    return chunks

# This function will process a single opinion, by cutting it into chunks of maximum token size, to see whether a particular canon was invoked.
def gpt_single_opinion_single_canon_by_token_limit(opinion_text, canon_name, canon_description, token_limit = 7500, model_name="gpt-4", cot = False, few_shot_messages = None):
    # If the opinion_text is None, return None
    if pd.isnull(opinion_text):
        return None
    
    adjusted_token_limit = token_limit - count_tokens(canon_description) - (count_tokens(canon_name) * 2)
    if few_shot_messages is not None:
        adjusted_token_limit = adjusted_token_limit - count_tokens(few_shot_messages)

    # Chunk the opinion_text into strings of maximum token size = token_limit
    opinion_chunks = chunk_text(opinion_text, adjusted_token_limit)

    # Create a dictionary to hold the results
    results = {}

    # For each chunk in opinion_chunks:
    for chunk in opinion_chunks:
        # Get the GPT analysis of the chunk
        if cot == False:
            gpt_analysis = apply_one_canon_to_passage(chunk, canon_name, canon_description, model_name=model_name, few_shot_messages=few_shot_messages)
        else:
            
            gpt_analysis = apply_one_canon_to_passage_cot(chunk, canon_name, canon_description, model_name=model_name, few_shot_messages=few_shot_messages)

        # If the GPT analysis is not None, add it to the results dictionary with the chunk as the key
        if gpt_analysis is not None:
            results[chunk] = gpt_analysis

    # If the results dictionary is empty, return None
    if len(results) == 0:
        return None

    # Return the results dictionary
    return results

# This function will use GPT to process a set number of opinions, given a certain token limit, to see whether a specific canon was invoked.
def gpt_multiple_opinions_single_canon_by_token_limit(canon_name = 'Rule against surplusage', token_limit = 7500, number_of_opinions = 100, model_name="gpt-4", 
                                                      cot = False, few_shot_messages = None, save_filepath_json = r'gdrive/My Drive/Computational/gpt_results.json', 
                                                      save_filepath_excel = r'gdrive/My Drive/Computational/gpt_results.xlsx', 
                                                      load_filepath_excel = r'gdrive/My Drive/Computational/gpt_results.xlsx',
                                                      pull_non_matching_canons = False):

    
    # Load canon_list.xlsx (which contains descriptions of canons) into a DataFrame
    file_path = r'gdrive/My Drive/Computational/canon_list.xlsx'
    canon_description_df = pd.read_excel(file_path)
    
    # Set which canon we'll be analyzing
    # Get canon_description for relevant canon from canon_description_df
    canon_description = canon_description_df[canon_description_df['canon'] == canon_name].iloc[0]['description']

    if pull_non_matching_canons == False:
        canon_df = load_quote_list(load_from_file=True)

        # load canon_quotes_with_case_info_and_best_match_bert.json into a DataFrame
        file_path = r'gdrive/My Drive/Computational/canon_quotes_with_case_info_and_best_match_bert.json'
        canons_with_best_match_df = pd.read_json(file_path, orient='records')

        # Find which values in the "Canon" column are most common and print the top 5
        print(canon_df['Canon'].value_counts().head(5))

        # Get the rows from canon_df where "Canon" is a specific canon
        one_canon_df = canons_with_best_match_df[canons_with_best_match_df['Canon'] == canon_name]
    else:
        # To find the canons to be analyzed, simply load from random_cases_without_canon.json
        file_path = r'gdrive/My Drive/Computational/random_cases_without_canon.json'
        one_canon_df = pd.read_json(file_path, orient='records')

    # If gpt_results.xlsx exists, load it into a DataFrame
    file_path = load_filepath_excel
    if os.path.exists(file_path):
        gpt_results_df = pd.read_excel(file_path)
    # Otherwise, create an empty DataFrame with the following columns: case_name, case_citation, canon, gpt_output
    else:
        gpt_results_df = pd.DataFrame(columns=['case_name', 'case_citation', 'canon', 'gpt_output', 'token_limit', 'llm_model', 'cot', 'few_shot', 'chunk_text'])

    # Create boolean variable is_few_shot
    if few_shot_messages is None:
        is_few_shot = False
    else:
        is_few_shot = True



    # For each of the first number_of_opinions rows in one_canon_df, if the row's "CaseName" is not in gpt_results_df, apply gpt_single_opinion_single_canon_by_token_limit to the row's "opinion_text" column
    count = 0
    for index, row in one_canon_df.iterrows():
        # If statement is true if either of the following are true:
        # 1. The row's "CaseName" is not in gpt_results_df
        # 2. The row's "CaseName" is in gpt_results_df, but there is no row containing the row's "CaseName" which has a "token_limit" value of token_limit AND a value in "llm_model" column of model_name
        # 3. The row's "CaseName" is in gpt_results_df, but there is no row containing the row's "CaseName" which has a "token_limit" value of token_limit AND a value in "llm_model" column of model_name AND a value in "cot" column of cot
        # 4. The row's "CaseName" is in gpt_results_df, but there is no row containing the row's "CaseName" which has a "token_limit" value of token_limit AND a value in "llm_model" column of model_name AND a value in "cot" column of cot AND a value in "few_shot" column of is_few_shot
        if (row['CaseName'] not in gpt_results_df['case_name'].values) or \
            ((row['CaseName'] in gpt_results_df['case_name'].values) and \
                ((gpt_results_df[(gpt_results_df['case_name'] == row['CaseName']) & (gpt_results_df['token_limit'] == token_limit) & (gpt_results_df['llm_model'] == model_name)].shape[0] == 0) or \
                (gpt_results_df[(gpt_results_df['case_name'] == row['CaseName']) & (gpt_results_df['token_limit'] == token_limit) & (gpt_results_df['llm_model'] == model_name) & (gpt_results_df['cot'] == cot)].shape[0] == 0) or \
                (gpt_results_df[(gpt_results_df['case_name'] == row['CaseName']) & (gpt_results_df['token_limit'] == token_limit) & (gpt_results_df['llm_model'] == model_name) & (gpt_results_df['cot'] == cot) & (gpt_results_df['few_shot'] == is_few_shot)].shape[0] == 0))):
            # Print the case name and citation
            print(row['CaseName'])
            print(row['CaseCitation'])

            # Apply gpt_single_opinion_single_canon to the row's "opinion_text" column
            results = gpt_single_opinion_single_canon_by_token_limit(row['opinion_text'], canon_name, canon_description, token_limit = token_limit, model_name=model_name, cot = cot, few_shot_messages = few_shot_messages)

            # If results is not None, add the results to gpt_results_df 
            if results is not None:
                # Results is a dictionary with chunks as keys and results as values, add each key-value pair in the dictionary as a row to gpt_results_df, with each key in the column "chunk_text" and each value in the column "gpt_output"
                for chunk, result in results.items():
                    # Create a new row in gpt_results_df
                    new_row = {'case_name': row['CaseName'], 'case_citation': row['CaseCitation'], 'canon': canon_name, 'gpt_output': result, 'token_limit': token_limit, 'llm_model': model_name, 'chunk_text': chunk, 'cot': cot, 'few_shot': is_few_shot}
                    gpt_results_df = pd.concat([gpt_results_df, pd.DataFrame(new_row, index=[0])], ignore_index=True)

                # Save gpt_results_df to gpt_results.json
                gpt_results_df.to_json(save_filepath_json, orient='records')

                # Save gpt_results_df to gpt_results.xlsx
                gpt_results_df.to_excel(save_filepath_excel, index=False)

                # Print the results
                print(results)
            
            print(row['CaseName'])
            print(row['CaseCitation'])
            count += 1
            if count == number_of_opinions:
                break

# This function will start with the canon_quote_list but will specifically look for cases that do NOT include the use of a canon.
# It will return a random assortment of cases that do not include the canon.
def get_random_cases_without_canon(canon_name, number_of_cases, 
                                   save_file_path = r'gdrive/My Drive/Computational/random_cases_without_canon.json',
                                   save_file_path_excel = r'gdrive/My Drive/Computational/random_cases_without_canon.xlsx'):
    # load canon_quotes_with_case_info_and_best_match_bert.json into a DataFrame
    file_path = r'gdrive/My Drive/Computational/canon_quotes_with_case_info_and_best_match_bert.json'
    canons_with_best_match_df = pd.read_json(file_path, orient='records')

    # Get the rows from canon_df where "Canon" is NOT a specific canon
    not_one_canon_df = canons_with_best_match_df[canons_with_best_match_df['Canon'] != canon_name]

    # Get the rows from canon_df where "Canon" is a specific canon
    one_canon_df = canons_with_best_match_df[canons_with_best_match_df['Canon'] == canon_name]

    # Get a random sample of number_of_cases from not_one_canon_df where there is no row in one_canon_df with the same "CaseName" value
    random_cases_df = not_one_canon_df[~not_one_canon_df['CaseName'].isin(one_canon_df['CaseName'])].sample(n=number_of_cases)

    # Save random_cases_df to save_file_path
    random_cases_df.to_json(save_file_path, orient='records')

    # Save random_cases_df to save_file_path_excel
    random_cases_df.to_excel(save_file_path_excel, index=False)

    # Return a list of the values in the "CaseName" column of random_cases_df
    return random_cases_df['CaseName'].values.tolist()


# This function will take two filepaths for dataframes and will return a dataframe combining the two dataframes,
# with the first dataframe's rows first and the second dataframe's rows second. Any duplicative rows
# will be included only once.
def combine_two_dataframes(filepath1, filepath2, save_filepath):
    # Load the dataframes from filepath1 and filepath2, which are Excel files
    df1 = pd.read_excel(filepath1)
    # Print column names and types
    print(df1.dtypes)
    # Import df2, specifying that column "few_shot" should be boolean
    df2 = pd.read_excel(filepath2, dtype={'few_shot': bool})
    # Print column names and types
    print(df2.dtypes)

    # Combine the two dataframes
    combined_df = pd.concat([df1, df2])

    # Drop any duplicate rows
    combined_df = combined_df.drop_duplicates()

    # Save the combined dataframe to save_filepath
    combined_df.to_excel(save_filepath, index=False)

    # Return the combined dataframe
    return combined_df

from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sklearn.base import BaseEstimator, TransformerMixin

class GensimDoc2VecVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, vector_size=100, learning_rate=0.02, epochs=20):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self._model = None
        self.vector_size = vector_size
        self.workers = 1  # Use 1 worker thread for reproducibility

    def fit(self, X, y=None):
        tagged_x = [TaggedDocument(row, [i]) for i, row in enumerate(X)]
        model = Doc2Vec(vector_size=self.vector_size, min_count=2, workers=self.workers)
        model.build_vocab(tagged_x)
        model.train(tagged_x, total_examples=model.corpus_count, epochs=self.epochs)

        self._model = model
        return self

    def transform(self, X):
        return np.array([self._model.infer_vector(row.split()) for row in X])



# This function will use scikit-learn to train a logistic regression model and tf-idf vectorizer to predict whether a passage from 
# a Supreme Court opinion includes an application of the rule against surplusage.
# Function input = dataframe containing the following columns: case_name, case_text, has_canon
def train_model(df, pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,3))),
        ('clf', LogisticRegression(solver='liblinear'))
    ])):
    # Ensure input DataFrame is in expected format
    assert isinstance(df, pd.DataFrame)
    assert 'case_name' in df.columns
    assert 'case_text' in df.columns
    assert 'has_canon' in df.columns

    # Drop rows from df where case_text is None
    df = df.dropna(subset=['case_text'])

    # Convert boolean values in 'has_canon' to integers
    df['has_canon'] = df['has_canon'].astype(int)

    # Print number of rows in df with has_canon == 1
    print(f"Number of rows in df with has_canon == 1: {df[df['has_canon'] == 1].shape[0]}")

    # Print average of has_canon in df
    print(f"Average of has_canon in df: {df['has_canon'].mean()}")

    # Split the data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(df['case_text'], df['has_canon'], random_state=42)

    # Fit the model
    pipeline.fit(X_train, y_train)

    # Predict on the test set
    predictions = pipeline.predict(X_test)

    # Print the pipeline used
    print(pipeline)

    # Print the classification report
    print(classification_report(y_test, predictions))

    return pipeline

# Create dataframe cases_and_quotes_df from canon_quotes_with_case_info.json
with open(r'G:/My Drive/Computational/canon_quotes_with_case_info.json', 'rb') as f:
    result = chardet.detect(f.read())  # or readline if the file is large

cases_and_quotes_df = pd.read_json(r'G:/My Drive/Computational/canon_quotes_with_case_info.json', encoding=result['encoding'])

# Add column "has_canon" to cases_and_quotes_df, which is true if and only if the value in the "Canon" column == "Rule against surplusage"
cases_and_quotes_df['has_canon'] = cases_and_quotes_df['Canon'] == 'Rule against surplusage'

# Print percentage of rows where has_canon is true
print(f"Percentage of rows where has_canon is true: {cases_and_quotes_df['has_canon'].mean()}")

# Generate new dataframe logistic_regression_df, which contains only the columns "case_name", "case_text", and "has_canon"
# The new dataframe is populated by stepping through cases_and_quotes_df and, for each row, importing "CaseName" as case_name,
# "opinion_text" as case_text, and calculating has_canon by seeing if there is any row in CaseName 
# where the value in the "Canon" column == "Rule against surplusage". If so, has_canon is true, otherwise it is false.
logistic_regression_df = pd.DataFrame(columns=['case_name', 'case_text', 'has_canon'])
for index, row in cases_and_quotes_df.iterrows():
    # Check to see if there is already a row in logistic_regression_df with the same case_name. If so, skip this row.
    if row['CaseName'] in logistic_regression_df['case_name'].values:
        continue

    new_row = {'case_name': row['CaseName'], 'case_text': row['opinion_text'], 'has_canon': cases_and_quotes_df[cases_and_quotes_df['CaseName'] == row['CaseName']]['has_canon'].any()}
    logistic_regression_df = pd.concat([logistic_regression_df, pd.DataFrame(new_row, index=[0])], ignore_index=True)

# Print percentage of rows where has_canon is true
print(f"Percentage of rows where has_canon is true: {logistic_regression_df['has_canon'].mean()}")

# Generate a balanced sample of logistic_regression_df, with 50% of rows where has_canon is true and 50% of rows where has_canon is false.
# Use a random seed of 42. Sampling should be without replacement and all rows where has_canon is true should be included.
number_of_rows_with_canon = logistic_regression_df[logistic_regression_df['has_canon'] == True].shape[0]
logistic_regression_df = pd.concat([logistic_regression_df[logistic_regression_df['has_canon'] == True].sample(n=number_of_rows_with_canon, random_state=42), logistic_regression_df[logistic_regression_df['has_canon'] == False].sample(n=number_of_rows_with_canon, random_state=42)])

# Save logistic_regression_df to logistic_regression_df.xlsx
logistic_regression_df.to_excel(r'G:/My Drive/Computational/logistic_regression_df.xlsx', index=False)

# Train the model with a logistic regression pipeline
model = train_model(logistic_regression_df)

# Define a new pipeline using a linear support vector machine
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,3))),
    ('clf', LinearSVC())
])

model = train_model(logistic_regression_df, pipeline)

pipeline = Pipeline([
    ('doc2vec', GensimDoc2VecVectorizer(vector_size=50)),
    ('clf', LinearSVC())
])

model = train_model(logistic_regression_df, pipeline)

# Define a new pipeline using a random forest classifier
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,3))),
    ('clf', RandomForestClassifier())
])

model = train_model(logistic_regression_df, pipeline)

pipeline = Pipeline([
    ('doc2vec', GensimDoc2VecVectorizer(vector_size=50)),
    ('clf', RandomForestClassifier())
])

model = train_model(logistic_regression_df, pipeline)

# Define a new pipeline using a Multinomial Naive Bayes classifier
pipeline = Pipeline([
    ('count_vectorizer', CountVectorizer(max_features=5000, ngram_range=(1,3))),
    ('clf', MultinomialNB())
])

model = train_model(logistic_regression_df, pipeline)



# Define a new pipeline using Doc2Vec and a logistic regression classifier
pipeline = Pipeline(steps=[
    ('doc2vec', GensimDoc2VecVectorizer(vector_size=50)),
    ('log_reg', LogisticRegression())
])

model = train_model(logistic_regression_df, pipeline)




#gpt_results_filepath_excel_1 = r'gdrive/My Drive/Computational/gpt_results_final_final.xlsx'
#gpt_results_filepath_excel_2 = r'gdrive/My Drive/Computational/gpt_fine_tuned_results.xlsx'
#gpt_results_savepath = r'gdrive/My Drive/Computational/gpt_results_final.xlsx'
# combine_two_dataframes(gpt_results_filepath_excel_1, gpt_results_filepath_excel_2, gpt_results_savepath)


test_paragraph = "That interpretation runs aground because it either renders superfluous text Congress included or requires adding text Congress did not. It would be pointless to define disposable income in such detail, based on data during a specific 6-month period, if a court were free to set the resulting figure aside whenever it appears to be a poor predictor. And since “disposable income” appears nowhere else in § 1325(b), then unless § 1325(b)(2)’s definition applies to “projected disposable income” in § 1325(b)(1)(B), it does not apply at all."

canon_name = "Rule against surplusage"

canon_description = "The rule against surplusage states that we should, if possible, give every word or phrase effect. Under the rule against surplusage, no word or phrase should be ignored or needlessly given an interpretation that causes it to duplicate another or have no consequence. In other words, 'avoid a reading that renders some words altogether redundant.' For example: 18 U.S.C. § 2314 punishes anyone who 'with unlawful or fraudulent intent, transports in interstate . . . commerce any falsely made, forged, altered or counterfeited securities . . . , knowing the same to have been falsely made, forged, altered or counterfeited.' The vehicle titles in question were obviously not 'forged, altered or counterfeited,' and the defendant argued that they were not 'falsely made' either because the people who made them believed them to be accurate. The dissent (Scalia) rejected this argument because it would render 'falsely made' redundant with 'forged' and 'counterfeited.'"

few_shot_messages = [
    {"role": "user",
        "content": "You are attempting to identify whether a passage from a Supreme Court opinion includes an application of the 'Rule against surplusage', a canon of construction used by judges. The rule against surplusage states that we should, if possible, give every word or phrase effect. Under the rule against surplusage, no word or phrase should be ignored or needlessly given an interpretation that causes it to duplicate another or have no consequence. In other words, 'avoid a reading that renders some words altogether redundant.' For example: 18 U.S.C. § 2314 punishes anyone who 'with unlawful or fraudulent intent, transports in interstate . . . commerce any falsely made, forged, altered or counterfeited securities . . . , knowing the same to have been falsely made, forged, altered or counterfeited.' The vehicle titles in question were obviously not 'forged, altered or counterfeited,' and the defendant argued that they were not 'falsely made' either because the people who made them believed them to be accurate. The dissent (Scalia) rejected this argument because it would render 'falsely made' redundant with 'forged' and 'counterfeited.'\n\nHere is the passage from a Supreme Court opinion:\n\nThe Court in McDonnell Douglas set forth a burden-shifting scheme for discriminatory-treatment cases. Under McDonnell Douglas, a plaintiff must first establish a prima facie case of discrimination. The burden then shifts to the employer to articulate a legitimate, nondiscriminatory reason for its employment action^ 411 U. S., at 802. If the employer meets this burden, the presumption of intentional discrimination disappears, but the plaintiff can still prove disparate treatment by, for instance, offering evidence demonstrating that the employer’s explanation is pretextual. See Reeves v. Sanderson Plumbing Products, Inc., 530 U. S. 133, 143 (2000). The Courts of Appeals have consistently utilized this burden-shifting approach when reviewing motions for summary judgment in disparate-treatment cases. See, e. g., Pugh v. Attica, 259 F. 3d 619, 626 (CA7 2001) (applying burden-shifting approach to an ADA disparate-treatment claim).\n\nIdentify whether the rule against surplusage appears in the passage from the Supreme Court opinion. Begin your answer with either 'yes' or 'no'. If the answer is yes, indicate whether the rule against surplusage was used with approval or mentioned but not applied, and quote the specific sentences where the canon appeared. If the answer is no, do not provide further explanation."},
    {"role": "assistant", "content": "No."},
    {"role": "user", "content": "You are attempting to identify whether a passage from a Supreme Court opinion includes an application of the 'Rule against surplusage', a canon of construction used by judges. The rule against surplusage states that we should, if possible, give every word or phrase effect. Under the rule against surplusage, no word or phrase should be ignored or needlessly given an interpretation that causes it to duplicate another or have no consequence. In other words, 'avoid a reading that renders some words altogether redundant.' For example: 18 U.S.C. § 2314 punishes anyone who 'with unlawful or fraudulent intent, transports in interstate . . . commerce any falsely made, forged, altered or counterfeited securities . . . , knowing the same to have been falsely made, forged, altered or counterfeited.' The vehicle titles in question were obviously not 'forged, altered or counterfeited,' and the defendant argued that they were not 'falsely made' either because the people who made them believed them to be accurate. The dissent (Scalia) rejected this argument because it would render 'falsely made' redundant with 'forged' and 'counterfeited.'\n\nHere is the passage from a Supreme Court opinion:\n\n"
     + "The dissent's interpretation of § 402.03 is similarly implausible. The dissent would read the regulation as simply clarifying that discretionary agency actions are included within the scope of § 7(a)(2), but not confining the statute's reach to such actions. See post, at 679-682. But this reading would render the regulation entirely superfluous. Nothing in either § 7(a)(2) or the other agency regulations interpreting that section, see § 402.02, suggests that discretionary actions are excluded from the scope of the ESA, and there is thus no need for a separate regulation to bring them within the statute's scope. On the dissent’s reading, §402.03’s reference to 'discretionary' federal involvement is mere surplusage, and we have cautioned against reading a text in a way that makes part of it redundant. See, e.g., TRW Inc. v. Andrews, 534 U. S. 19, 31 (2001)."
     + "\n\nIdentify whether the rule against surplusage appears in the passage from the Supreme Court opinion. Begin your answer with either 'yes' or 'no'. If the answer is yes, indicate whether the rule against surplusage was used with approval or mentioned but not applied, and quote the specific sentences where the canon appeared. If the answer is no, do not provide further explanation."},
    {"role": "assistant", "content": "Yes, the rule against surplusage appears in the passage from the Supreme Court opinion. The rule is used with approval. The sentences where the canon appears are: \"But this reading would render the regulation entirely superfluous... On the dissent’s reading, §402.03’s reference to 'discretionary' federal involvement is mere surplusage, and we have cautioned against reading a text in a way that makes part of it redundant. See, e.g., TRW Inc. v. Andrews, 534 U. S. 19, 31 (2001).\""}
]

# apply_one_canon_to_passage(paragraph = test_paragraph, canon_name = canon_name, canon_description = canon_description, model_name = "gpt-3.5-turbo", few_shot_messages = few_shot_messages)


# get_random_cases_without_canon('Rule against surplusage', 152)

# This function will use GPT to process a set number of opinions, given a certain token limit, 
# to see whether a specific canon was invoked.

""" gpt_multiple_opinions_single_canon_by_token_limit(token_limit = 1000, number_of_opinions = 200, model_name = 'gpt-3.5-turbo',
                                                  cot = False, few_shot_messages = few_shot_messages,
                                                  save_filepath_json = r'gdrive/My Drive/Computational/gpt_results_final.json', 
                                                      save_filepath_excel = r'gdrive/My Drive/Computational/gpt_results_final.xlsx',
                                                      load_filepath_excel=r'gdrive/My Drive/Computational/gpt_results_final.xlsx',
                                                      pull_non_matching_canons = True
                                                  )

gpt_multiple_opinions_single_canon_by_token_limit(token_limit = 1000, number_of_opinions = 200, model_name = 'gpt-3.5-turbo',
                                                  cot = True, few_shot_messages = None,
                                                  save_filepath_json = r'gdrive/My Drive/Computational/gpt_results_final.json', 
                                                      save_filepath_excel = r'gdrive/My Drive/Computational/gpt_results_final.xlsx',
                                                      load_filepath_excel=r'gdrive/My Drive/Computational/gpt_results_final.xlsx',
                                                      pull_non_matching_canons = True
                                                  ) """

"""
gpt_multiple_opinions_single_canon_by_token_limit(token_limit = 1000, number_of_opinions = 500, model_name = 'gpt-4',
                                                  cot = False, few_shot_messages = None,
                                                  save_filepath_json = r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4_1000_tokens.json', 
                                                      save_filepath_excel = r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4_1000_tokens.xlsx',
                                                      load_filepath_excel=r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4_1000_tokens.xlsx',
                                                      pull_non_matching_canons = True
                                                  )

gpt_multiple_opinions_single_canon_by_token_limit(token_limit = 7450, number_of_opinions = 500, model_name = 'gpt-4',
                                                  cot = False, few_shot_messages = None,
                                                  save_filepath_json = r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4_1000_tokens.json', 
                                                      save_filepath_excel = r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4_1000_tokens.xlsx',
                                                      load_filepath_excel=r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4_1000_tokens.xlsx',
                                                      pull_non_matching_canons = True
                                                  )
"""
"""
gpt_multiple_opinions_single_canon_by_token_limit(token_limit = 3000, number_of_opinions = 500, model_name = 'gpt-3.5-turbo',
                                                  cot = False, few_shot_messages = few_shot_messages,
                                                  save_filepath_json = r'gdrive/My Drive/Computational/gpt_results_all.json', 
                                                      save_filepath_excel = r'gdrive/My Drive/Computational/gpt_results_all.xlsx',
                                                      load_filepath_excel=r'gdrive/My Drive/Computational/gpt_results_all.xlsx',
                                                      pull_non_matching_canons = False
                                                  )

gpt_multiple_opinions_single_canon_by_token_limit(token_limit = 3000, number_of_opinions = 500, model_name = 'gpt-3.5-turbo',
                                                  cot = False, few_shot_messages = few_shot_messages,
                                                  save_filepath_json = r'gdrive/My Drive/Computational/gpt_results_all.json', 
                                                      save_filepath_excel = r'gdrive/My Drive/Computational/gpt_results_all.xlsx',
                                                      load_filepath_excel=r'gdrive/My Drive/Computational/gpt_results_all.xlsx',
                                                      pull_non_matching_canons = True
                                                  )
                                                  """
"""
gpt_multiple_opinions_single_canon_by_token_limit(token_limit = 3000, number_of_opinions = 500, model_name = 'gpt-4',
                                                  cot = False, few_shot_messages = None,
                                                  save_filepath_json = r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4.json', 
                                                      save_filepath_excel = r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4.xlsx',
                                                      load_filepath_excel=r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4.xlsx',
                                                      pull_non_matching_canons = True
                                                  )


gpt_multiple_opinions_single_canon_by_token_limit(token_limit = 3000, number_of_opinions = 500, model_name = 'gpt-4',
                                                  cot = False, few_shot_messages = None,
                                                  save_filepath_json = r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4.json', 
                                                      save_filepath_excel = r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4.xlsx',
                                                      load_filepath_excel=r'gdrive/My Drive/Computational/gpt_results_all_adding_gpt_4.xlsx',
                                                      pull_non_matching_canons = False
                                                  )
"""

# Apply the apply_one_canon_to_passage function to the row's "quote" column
#apply_one_canon_to_passage(row['best_match'], canon_name, canon_description)

# This function will use GPT to process a set number of opinions, given a certain token limit,
# to see whether a specific canon was invoked.
#gpt_multiple_opinions_single_canon_by_token_limit(token_limit = 100, number_of_opinions = 200, model_name = 'gpt-3.5-turbo', cot = True)

# For each row in canon_df, use find_quote_passage to find the passage in the opinion text that best matches the quote
# as well as the similarity score, then add the best match and the similarity score to the DataFrame
# canon_df[['best_match', 'similarity_score']] = canon_df.apply(find_quote_passage_bert, axis=1, result_type='expand')

# Save the DataFrame to a JSON file
#file_path = r'gdrive/My Drive/Computational/canon_quotes_with_case_info_and_best_match.json'
#canon_df.to_json(file_path, orient='records')

# Save canon_df to an Excel file
#file_path = r'gdrive/My Drive/Computational/canon_quotes_with_case_info_and_best_match.xlsx'
#canon_df.to_excel(file_path, index=False)

