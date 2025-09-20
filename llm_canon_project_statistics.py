# The purpose of this file is to calculate statistics on the data generated for the LLM canon project

import os
import sys
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fuzzywuzzy import fuzz
import json
from datetime import datetime
import seaborn as sns


# Given a dataframe, this function extracts the information from the gpt_output column and puts it into a new column
# The relevant information is (a) Whether the gpt_output begins with "yes" (case insensitive) or "no"
# and (b) a list of all substrings contained within quotation marks from the gpt_output
def extract_info_from_gpt_output(df):
    """
    Extracts the information from the gpt_output column and puts it into a new column.

    Parameters:
    df (pandas.DataFrame): DataFrame containing the data columns case_name, case_citation, canon, gpt_output, token_limit, and llm_model.

    Returns:
    pandas.DataFrame: DataFrame containing the data columns case_name, case_citation, canon, gpt_output, token_limit, llm_model, gpt_output_begins_with_yes, and gpt_output_quoted_substrings.
    """
    # Add column indicating whether gpt_output begins with "yes" (case insensitive)
    df['gpt_output_begins_with_yes'] = df['gpt_output'].str.lower().str.startswith('yes')

    df['gpt_output_quoted_substrings'] = df['gpt_output'].str.findall(r'"([^"]*)"')
    return df

# Load the data
def load_gpt_results(file_name = r'G:\My Drive\Computational\gpt_results.xlsx'):
    df = pd.read_excel(file_name, sheet_name='Sheet1')

    # Replace values of 7375, 7475, and 7500 in the column token_limit with the value "max"
    df['token_limit'] = df['token_limit'].replace([7375, 7475, 7500], 7450)
    df['token_limit'] = df['token_limit'].replace([3100, 3200, 3300, 3400, 3500], 3000)
    df['token_limit'] = df['token_limit'].replace([1450, 1500, 1600, 1700], 1300)

    # If the value in the gpt_output column starts with "The answer is yes", then replace it with "Yes"
    df['gpt_output'] = df['gpt_output'].str.replace(r'^The answer is yes', 'Yes')

    # Add columns to df that contain the information from the gpt_output column
    df = extract_info_from_gpt_output(df)

    # Print number of rows in df
    print(len(df))

    return df

# Data columns in df are: case_name, case_citation, canon, gpt_output, token_limit, llm_model
# The key statistic is whether, for each case, at least one row has gpt_output that begins with "yes" (case insensitive)
# This function calculates this statistic for each combination of case_name, token_limit, and llm_model

def calculate_key_statistic(df):
    """
    Calculates the key statistic for each combination of case_name, token_limit, and llm_model in the given DataFrame.

    Parameters:
    df (pandas.DataFrame): DataFrame containing the data columns case_name, case_citation, canon, gpt_output, token_limit, and llm_model.

    Returns:
    pandas.DataFrame: DataFrame containing the key statistic for each combination of case_name, token_limit, llm_model, cot, and few_shot.
    """
    df['gpt_output'] = df['gpt_output'].str.lower()
    df['key_statistic'] = df['gpt_output'].str.startswith('yes').groupby([df['case_name'], df['token_limit'], df['llm_model'], df['cot'], df['few_shot']]).transform('any')
    return df[['case_name', 'token_limit', 'llm_model', 'cot', 'few_shot', 'key_statistic', 'gpt_output', 'chunk_text']].drop_duplicates()

# Take the results from calculate_key_statistic and then summarize what percentage of cases have at least one row of gpt_output
# that begins with "yes" for each combination of token_limit and llm_model

def summarize_key_statistic(df):
    """
    Summarizes the key statistic for each combination of token_limit and llm_model in the given DataFrame.

    Parameters:
    df (pandas.DataFrame): DataFrame containing the key statistic for each combination of case_name, token_limit, and llm_model.

    Returns:
    pandas.DataFrame: DataFrame containing the summary of the key statistic for each combination of token_limit and llm_model.
    """
    summary = df.groupby(['token_limit', 'llm_model', 'cot', 'few_shot', 'human_coded'])['key_statistic'].mean().reset_index()
    summary['percentage'] = summary['key_statistic'] * 100

    print(summary)

    return summary[['token_limit', 'llm_model', 'cot', 'few_shot', 'human_coded', 'percentage']]

# This function will take a dataframe of GPT results and compare it against a dataframe of human-coded results
# Specifically, it will first merge the gpt_results_df with the human_coded_df on the case_name column. Then, for each row where gpt_output_begins_with_yes is True,
# it will check whether the value in "gpt_output_quoted_substrings" is contained either in the "quote" column or the "best_match"
# column of human_coded_df. The function will add a column to the merged dataframe indicating whether the gpt_output_quoted_substrings
# is contained in either the "quote" column or the "best_match" column of human_coded_df. The function will then return the merged dataframe.
def compare_gpt_results_against_human_coded_results(gpt_results_df, human_coded_df):
    """
    Compares the GPT results against the human-coded results.

    Parameters:
    gpt_results_df (pandas.DataFrame): DataFrame containing the data columns case_name, case_citation, canon, gpt_output, token_limit, llm_model, gpt_output_begins_with_yes, and gpt_output_quoted_substrings.
    human_coded_df (pandas.DataFrame): DataFrame containing the data columns case_name, case_citation, canon, quote, best_match, and best_match_citation.

    Returns:
    pandas.DataFrame: DataFrame containing the data columns case_name, case_citation, canon, gpt_output, token_limit, llm_model, gpt_output_begins_with_yes, gpt_output_quoted_substrings, and gpt_output_quoted_substrings_in_human_coded_results.
    """

    # Add column indicating whether gpt_output_quoted_substrings is contained in either the "quote" column or the "best_match" column of human_coded_df
    gpt_results_df['gpt_output_quoted_substrings_in_human_coded_results'] = False

    # For each row in gpt_results_df ....
    for row in gpt_results_df.itertuples():
        # If gpt_output_begins_with_yes is True ...
        if row.gpt_output_begins_with_yes:
            # Then find the row in human_coded_df that has the same case_name as the current row in gpt_results_df
            # and add a column to the current row in gpt_results_df indicating whether any string in the list "gpt_output_quoted_substrings" is contained either in the "quote" column or the "best_match" column of human_coded_df
            # Use fuzzywuzzy for this comparison
            # If the fuzzywuzzy score is greater than 80, then set the value of gpt_output_quoted_substrings_in_human_coded_results to True
            # Otherwise, set the value of gpt_output_quoted_substrings_in_human_coded_results to False
            # If there is no row in human_coded_df that has the same case_name as the current row in gpt_results_df, then set the value of gpt_output_quoted_substrings_in_human_coded_results to False
            # If there is more than one row in human_coded_df that has the same case_name as the current row in gpt_results_df, then check each of these rows in human_coded_df and set the value of gpt_output_quoted_substrings_in_human_coded_results to True if any of these rows has a fuzzywuzzy score greater than 80
            human_coded_rows = human_coded_df.loc[human_coded_df['case_name'] == row.case_name]
            # Add columns "quote" and "best_match" from human_coded_rows to gpt_results_df
            gpt_results_df.loc[row.Index, 'quote'] = human_coded_rows['quote'].values[0]
            gpt_results_df.loc[row.Index, 'best_match'] = human_coded_rows['best_match'].values[0]

            for human_coded_row in human_coded_rows.itertuples():
                if fuzz.token_set_ratio(row.gpt_output_quoted_substrings, human_coded_row.quote) > 70 or fuzz.token_set_ratio(row.gpt_output_quoted_substrings, human_coded_row.best_match) > 70:
                    gpt_results_df.loc[row.Index, 'gpt_output_quoted_substrings_in_human_coded_results'] = True
                    break

    return gpt_results_df 

def analyze_gpt_results(gpt_results_df, original_df):
    """
    Analyzes whether gpt_output_quoted_substrings_in_human_coded_results is True for at least one row for each case_name.

    Parameters:
    gpt_results_df (pandas.DataFrame): DataFrame containing the data columns case_name, case_citation, token_limit, llm_model, and gpt_output_quoted_substrings_in_human_coded_results.

    Returns:
    pandas.DataFrame: DataFrame containing the data columns case_name, case_citation, token_limit, llm_model, and gpt_output_quoted_substrings_in_human_coded_results.
    """

    # Group gpt_results_df by case_name and check whether gpt_output_quoted_substrings_in_human_coded_results is True for at least one row in each group
    analyzed_df = gpt_results_df.groupby(['case_name', 'case_citation', 'token_limit', 'llm_model'])['gpt_output_quoted_substrings_in_human_coded_results'].any().reset_index()

    # Now summarize the results by token_limit and llm_model, printing the percentage of cases for which gpt_output_quoted_substrings_in_human_coded_results is True
    analyzed_df = analyzed_df.groupby(['token_limit', 'llm_model'])['gpt_output_quoted_substrings_in_human_coded_results'].mean().reset_index()
    
    # Print the results
    print(analyzed_df)

    # Now subset gpt_results_df to include only rows for which gpt_output_quoted_substrings_in_human_coded_results is False for all rows with that case_name, and output the results to an Excel file
    analyzed_df = gpt_results_df.groupby(['case_name', 'case_citation', 'token_limit', 'llm_model'])['gpt_output_quoted_substrings_in_human_coded_results'].all().reset_index()
    analyzed_df = analyzed_df.loc[analyzed_df['gpt_output_quoted_substrings_in_human_coded_results'] == False]
    # For each case_name, add to analyzed_df the "quote" and "best_match" columns from the first row in gpt_results_df that has that case_name
    for row in analyzed_df.itertuples():
        analyzed_df.loc[row.Index, 'quote'] = gpt_results_df.loc[gpt_results_df['case_name'] == row.case_name]['quote'].values[0]
        analyzed_df.loc[row.Index, 'best_match'] = gpt_results_df.loc[gpt_results_df['case_name'] == row.case_name]['best_match'].values[0]

    # Add the gpt_output_quoted_substrings column from original_df to analyzed_df
    analyzed_df = analyzed_df.merge(original_df[['case_name', 'case_citation', 'token_limit', 'llm_model', 'gpt_output_quoted_substrings']], on=['case_name', 'case_citation', 'token_limit', 'llm_model'], how='left')

    analyzed_df.to_excel(r'G:\My Drive\Computational\gpt_results_with_no_human_coded_results.xlsx', index=False)

    return analyzed_df

# This function will step through a dataframe and take the strings in the lists under the gpt_output_quoted_substrings column
# It will then construct a dictionary from these strings, with the keys being the strings and the values being the
# best match for the key among the values in the dictionary using fuzzywuzzy matching. As each key is added, 
# the function will check whether an acceptable match (fuzzywuzzy score > 80) already exists in the dictionary, and if so,
# it will add the key to the dictionary with the value of the acceptable match. If not, it will add the key to the dictionary
# with the value equal to the key.
def construct_dictionary_from_gpt_output_quoted_substrings(df):
    """
    Constructs a dictionary from the strings in the lists under the gpt_output_quoted_substrings column of a dataframe.

    Parameters:
    df (pandas.DataFrame): DataFrame containing the data column gpt_output_quoted_substrings.

    Returns:
    dict: Dictionary with the keys being the strings in the lists under the gpt_output_quoted_substrings column of df and the values being the best match for the key among the values in the dictionary using fuzzywuzzy matching.
    """

    # Initialize an empty dictionary
    dictionary = {}

    # Step through each row in df
    for row in df.itertuples():
        # Step through each string in the list under the gpt_output_quoted_substrings column
        for string in row.gpt_output_quoted_substrings:
            # Initialize a variable to keep track of whether a match has been found
            match_found = False
            # Step through each value in dictionary, and if the fuzzywuzzy score between string and key is greater than 80,
            # add string to dictionary with the value of that matching value
            for key, value in dictionary.items():
                if fuzz.ratio(string, value) > 80:
                    dictionary[string] = value
                    match_found = True
                    break
            # If no match was found, add string to dictionary with the value of string
            if not match_found:
                dictionary[string] = string

    return dictionary

# This function simply generates a dictionary of cases 
def load_case_data(file_path = r'G:\My Drive\Computational\us_opinions.jsonl'):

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

# This function will take an existing dataframe with quotes from cases in it and add a column containing the
# paragraph from the case that the quote came from, using the load_case_data function to load the cases.
def add_paragraph_from_case_to_df(df, opinion_texts):
    """
    Adds a column containing the paragraph from the case that the quote came from to a dataframe containing quotes from cases.

    Parameters:
    df (pandas.DataFrame): DataFrame containing the data column gpt_output_quoted_substrings.
    cases (list): List of strings with case opinion text.

    Returns:
    pandas.DataFrame: DataFrame containing the data column gpt_output_quoted_substrings and a new column containing the paragraph from the case that the quote came from.
    """

    # Create a list to store the paragraph from the case that the quote came from
    paragraph_from_case = []

    # Step through each row in df
    for row in df.itertuples():
        # Initialize a variable to keep track of whether a match has been found
        match_found = False
        # Step through each case in cases
        for case in opinion_texts:
            # Step through each paragraph in the case
            for paragraph in case:
                # If the paragraph contains the string in the quote column, add the paragraph to paragraph_from_case
                if str(row.quote) in paragraph:
                    paragraph_from_case.append(paragraph)
                    match_found = True
                    break
            if match_found:
                break
        if not match_found:
            paragraph_from_case.append(None)

    # Add paragraph_from_case to df
    df['Paragraph From Case'] = paragraph_from_case

    return df



# This function will calculate the rate of false positives by stepping through each row in gpt_results_df and using the value in the
# gpt_output_quoted_substrings column to look up the value in the substring_dictionary dictionary, and then using the
# value in the substring_dictionary dictionary to look up the value in the annotated_df dataframe, and then using the
# value in the correct column of the annotated_df dataframe to determine whether the language model's assessment was
# correct. If ANY of the values in the gpt_output_quoted_substrings column of gpt_results_df do have a value of 1
# in the corresponding column of the annotated_df dataframe, then the language model's assessment was correct.
# If NONE of the values in the gpt_output_quoted_substrings column of gpt_results_df have a value of 1 in the
# corresponding column of the annotated_df dataframe, then the language model's assessment was incorrect.
# The function will print the rate of false positives for each combination of llm_model and token_limit.
def calculate_false_positive_rate(gpt_results_df, substring_dictionary, annotated_df):
    # Set up the "correct" column of gpt_results_df to be all None
    gpt_results_df['correct'] = None

    
    # Print number of rows in annotated_df
    print(len(annotated_df))

    # Print columns in annotated_df
    print(annotated_df.columns)
    
    # For each row in gpt_results_df...
    for index, row in gpt_results_df.iterrows():

        any_zeroes = False

        # gpt_output_quoted_substrings is a list of strings. For each string in gpt_output_quoted_substrings...
        for gpt_output_quoted_substring in row.gpt_output_quoted_substrings:
            
            # If gpt_output_quoted_substring is in substring_dictionary...
            if gpt_output_quoted_substring in substring_dictionary:

                # Check if the column 'quote' exists in df
                if 'quote' in annotated_df.columns:
                    # Pull the row from annotated_df whose value in the "quote" column matches substring_dictionary[gpt_output_quoted_substring]
                    # and store it in a variable called "annotated_df_row"
                    annotated_df_rows = annotated_df.loc[annotated_df['quote'] == substring_dictionary[gpt_output_quoted_substring]]
                else:
                    # Handle the case where the column 'quote' does not exist in df
                    print("Error: Column 'quote' does not exist in df.")
                    return

                # If len(annotated_df_rows) is 0, then continue
                if len(annotated_df_rows) == 0:
                    continue

                # annotated_df_rows is a dataframe with one row. Extract that row
                annotated_df_row = annotated_df_rows.iloc[0]


                # Check if the value in the correct column of annotated_df_row is None. If so, continue
                if annotated_df_row['correct'] == None:
                    continue
                # If the value in the substring_dictionary dictionary is 1 in the correct column of the annotated_df dataframe...
                if annotated_df_row['correct'] == 1:
                    # Set the value in the correct column of gpt_results_df to 1
                    gpt_results_df.loc[index, 'correct'] = 1
                    # Break out of the loop
                    break
                # If the value in the substring_dictionary dictionary is 0 in the correct column of the annotated_df dataframe...
                elif annotated_df_row['correct'] == 0:
                    # Then note that the value was zero for at least one of the strings in gpt_output_quoted_substrings
                    # and continue to the next string in gpt_output_quoted_substrings
                    any_zeroes = True
                    continue
        
        # If any_zeroes is True and the value in the correct column of gpt_results_df is still None...
        if any_zeroes and pd.isnull(gpt_results_df.loc[index, 'correct']):
            # Then set the value in the correct column of gpt_results_df to 0
            gpt_results_df.loc[index, 'correct'] = 0
    
    # Now summarize the results by llm_model and token_limit
    summary = gpt_results_df.groupby(['llm_model', 'token_limit']).agg({'correct': ['count', 'sum']})
    summary.columns = ['total', 'correct']
    summary['false_positive_rate'] = 1 - (summary['correct'] / summary['total'])
    summary = summary.reset_index()

    # Print the summary
    print(summary)

                    

# Calculate precision
def calculate_precision(group):
    tp = group['true_positive'].sum()  # true positives
    fp = group['false_positive'].sum()  # false positives

    if tp + fp == 0:  # to prevent division by zero
        precision = np.nan
    else:
        precision = tp / (tp + fp)
    
    return precision

# Calculate recall
def calculate_recall(group):
    tp = group['true_positive'].sum()  # true positives
    fn = group['false_negative'].sum()  # false negatives

    if tp + fn == 0:  # to prevent division by zero
        recall = np.nan
    else:
        recall = tp / (tp + fn)
    
    return recall

def generate_graph(df, save_filename, statistic='percent_correct', statistic_label='Accuracy', lines_between_dots=True):
    # Create a graph of the results in modified_summary. The x-axis should be token_limit, and there should be
    # a dot for each combination of llm_model, cot, and few_shot. The y-axis should be percent_correct.
    # There should also be a dotted red line labeled "human" at 0.883 and a dotted blue line labeled "random_forest" at 0.95.
    # The title should be "Accuracy of Language Models at Classifying Rule Against Surplusage"
    # The x-axis label should be "Token Limit"
    # The y-axis label should be "Accuracy"
    # The legend should be "llm_model, cot, few_shot"

    # Create a figure and axis object
    fig, ax = plt.subplots()

    if lines_between_dots:
        linestyle = "-"
    else:
        linestyle = ""

    # Extract the row with the human data
    human_row = df.loc[(df['llm_model'] == 'human') & (df['cot'] == False) & (df['few_shot'] == False)]

    # Extract the row with the random_forest data
    random_forest_row = df.loc[(df['llm_model'] == 'random_forest') & (df['cot'] == False) & (df['few_shot'] == False)]

    # Remove the human and random_forest rows from the dataframe
    df = df.loc[(df['llm_model'] != 'human') | (df['cot'] == True) | (df['few_shot'] == True)]
    df = df.loc[(df['llm_model'] != 'random_forest') | (df['cot'] == True) | (df['few_shot'] == True)]

    # Extract the statistic from the human row
    if not human_row.empty:
        human_statistic_value = human_row[statistic].values[0]
    else:
        human_statistic_value = 0

    # Extract the statistic from the random_forest row
    if not random_forest_row.empty:
        random_forest_statistic_value = random_forest_row[statistic].values[0]
    else:
        random_forest_statistic_value = 0

    # Plot the data points
    for name, group in df.groupby(['llm_model', 'cot', 'few_shot']):
        cot_label = 'no_cot' if not name[1] else 'cot'
        few_shot_label = 'yes_few_shot' if name[2] else 'no_few_shot'
        label = f"{name[0]}, {cot_label}, {few_shot_label}"
        ax.plot(group['token_limit'], group[statistic], marker='o', linestyle=linestyle, label=label)

    # Add the human line
    ax.axhline(y=human_statistic_value, linestyle='--', color='red', label='human')

    # Add the random_forest line
    ax.axhline(y=random_forest_statistic_value, linestyle='--', color='blue', label='random_forest')

    # Set the title and axis labels
    ax.set_title(statistic_label + ' of Language Models at Classifying Rule Against Surplusage')
    ax.set_xlabel('Input Token Length')
    ax.set_ylabel(statistic_label)

    # Set the y-axis and x-axis limits to zero
    ax.set_ylim(bottom=0, top=1)
    ax.set_xlim(left=0)

    # Add the legend
    ax.legend()

    # Save plt in save_filename
    fig.savefig(save_filename)

def generate_graph_with_characteristic_as_x_axis(df, save_filename, statistic='percent_correct', statistic_label='Accuracy',
                                                 lines_between_dots=True, characteristic='cot'):
    # Convert characteristic to string type
    df[characteristic] = df[characteristic].astype(str)

    # If characteristic is 'cot', then set alt_characteristic to 'few_shot'
    # and vice versa
    if characteristic == 'cot':
        alt_characteristic = 'few_shot'
    else:
        alt_characteristic = 'cot'

    human_row = df.loc[(df['llm_model'] == 'human')]
    random_forest_row = df.loc[(df['llm_model'] == 'random_forest')]
    df = df.loc[(df['llm_model'] != 'human') & (df['llm_model'] != 'random_forest')]

    if not human_row.empty:
        human_statistic_value = human_row[statistic].values[0]
    else:
        human_statistic_value = 0

    if not random_forest_row.empty:
        random_forest_statistic_value = random_forest_row[statistic].values[0]
    else:
        random_forest_statistic_value = 0

    # Create a new column combining llm_model, few_shot and token_limit for line grouping
    df['label'] = df['llm_model'] + ', ' + 'token_limit_' + df['token_limit'].astype(str) + ', ' + df[alt_characteristic].replace({True: 'yes_' + alt_characteristic, False: 'no_' + alt_characteristic})

    plt.figure(figsize=(6, 6))

    # Plot the data points and connect them with lines
    sns.lineplot(data=df, x=characteristic, y=statistic, hue='label', marker='o')

    # Add the human and random forest lines
    plt.axhline(y=human_statistic_value, linestyle='--', color='red', label='human')
    plt.axhline(y=random_forest_statistic_value, linestyle='--', color='blue', label='random_forest')

    # Set the title and axis labels
    plt.title(statistic_label + ' of Language Models at Classifying Rule Against Surplusage')
    plt.xlabel(characteristic.capitalize() + ' Status')
    plt.ylabel(statistic_label)

    # Set the y-axis and x-axis limits to zero
    plt.ylim(bottom=0, top=1)

    # Add the legend
    plt.legend()

    # Save plt in save_filename
    plt.savefig(save_filename)


# This function will evaluate the GPT results to test the percentage of true positives, false positives,
# and false negatives
def evaluate_gpt_results(df_filepath = r'G:/My Drive/Computational/gpt_results_all.xlsx',
                         human_annotated_df_filepath = r'G:/My Drive/Computational/canon_quotes_with_case_info_and_best_match_bert.json',
                         review_filepath = r'G:/My Drive/Computational/gpt_results_review.xlsx',
                         canon_in_question = "Rule against surplusage"):

    # Load the GPT results from an Excel file
    df = load_gpt_results(df_filepath)

    key_statistic_df = calculate_key_statistic(df)

    # Create a column called "human_coded" in key_statistic_summary and set all values to 0
    key_statistic_df['human_coded'] = 0

    # Load human-coded results from JSON file as a dataframe
    human_coded_df = pd.read_json(human_annotated_df_filepath)

    # Drop all rows in human_coded_df whose "Canon" column does not match canon_in_question
    human_coded_df = human_coded_df[human_coded_df['Canon'] == canon_in_question]

    # For each row in key_statistic_df...
    for index, row in key_statistic_df.iterrows():
        # If the value in "case_name" in key_statistic_df matches any value in "CaseName" in human_coded_df...
        if row['case_name'] in human_coded_df['CaseName'].values:
            # Then set the value in the "human_coded" column of key_statistic_df to 1
            key_statistic_df.loc[index, 'human_coded'] = 1

    # Correct human coding errors
    # Upload review file
    # Upload false_positives_already_reviewed.xlsx
    already_reviewed_filepath = r'G:/My Drive/Computational/false_positives_already_reviewed.xlsx'
    false_positives_already_reviewed_df = pd.read_excel(already_reviewed_filepath)

    # Create column in key_statistic_df called "ground_truth" and set values to equal "human_coded" column
    key_statistic_df['ground_truth'] = key_statistic_df['human_coded']

    # For each row in key_statistic_df...
    for index, row in key_statistic_df.iterrows():
        # If there is a row in false_positives_already_reviewed_df with the same case_name for which final_review == "1"...
        if len(false_positives_already_reviewed_df[(false_positives_already_reviewed_df['case_name'] == row['case_name']) & (false_positives_already_reviewed_df['final_review'] == 1)]) > 0:
            # Then set the value in the "ground_truth" column of key_statistic_df to 1
            key_statistic_df.loc[index, 'ground_truth'] = 1
    
    # Calculate the number of human errors, meaning unique case_name values in false_positives_already_reviewed_df for which 
    # final_review == "1"
    human_errors = len(false_positives_already_reviewed_df[false_positives_already_reviewed_df['final_review'] == 1]['case_name'].unique())
    print(human_errors)

    # Calculate total number of unique case_name values in key_statistic_df for which human_coded = 0
    total_false_human_codings = len(key_statistic_df[key_statistic_df['human_coded'] == 0]['case_name'].unique())

    # Calculate estimated error rate as (human_errors / total_false_human_codings) / 2
    human_false_negative_rate = human_errors / total_false_human_codings
    print("Estimated human false negative rate is " + str(human_false_negative_rate))

    # Get a subset of df where the value in the "human_coded" column is 0 and the value in the "gpt_output" column starts with "yes"
    false_positive_df = key_statistic_df[(key_statistic_df['human_coded'] == 0) & (key_statistic_df['gpt_output'].str.startswith('yes'))]

    # For each row in false_positive_df, remove that row if there is any row in false_positives_already_reviewed_df with the same
    # case_name for which final_review == "1"
    for index, row in false_positive_df.iterrows():
        if len(false_positives_already_reviewed_df[(false_positives_already_reviewed_df['case_name'] == row['case_name']) & (false_positives_already_reviewed_df['final_review'] == 1)]) > 0:
            false_positive_df = false_positive_df.drop(index)
    
    # For each row in false_positive_df, remove that row if there is any row in false_positives_already_reviewed_df with the same
    # case_name, token_limit, llm_model, cot, and few_shot
    for index, row in false_positive_df.iterrows():
        if len(false_positives_already_reviewed_df[(false_positives_already_reviewed_df['case_name'] == row['case_name']) & (false_positives_already_reviewed_df['token_limit'] == row['token_limit']) & (false_positives_already_reviewed_df['llm_model'] == row['llm_model']) & (false_positives_already_reviewed_df['cot'] == row['cot']) & (false_positives_already_reviewed_df['few_shot'] == row['few_shot'])]) > 0:
            false_positive_df = false_positive_df.drop(index)
    
    # Now add false_positive_df to false_positives_already_reviewed_df with final_review = None, using concat
    false_positive_df['final_review'] = None
    false_positives_already_reviewed_df = pd.concat([false_positives_already_reviewed_df, false_positive_df], ignore_index=True)

    # Now save false_positives_already_reviewed_df to false_positives_already_reviewed_with_additions.xlsx
    reviewed_with_additions_filepath = r'G:/My Drive/Computational/false_positives_already_reviewed_with_additions.xlsx'
    false_positives_already_reviewed_df.to_excel(reviewed_with_additions_filepath, index=False)

    key_statistic_summary = summarize_key_statistic(key_statistic_df)
    print(key_statistic_summary)


    # Collapse key_statistic_df so that there is only one row for each combination of 
    # 'case_name', 'llm_model', 'token_limit', 'cot', 'few_shot', and 'ground_truth'
    # Print columns in key_statistic_df
    print(key_statistic_df.columns)

    # Drop the 'chunk_text' and 'gpt_output' columns
    key_statistic_df = key_statistic_df.drop(columns=['chunk_text', 'gpt_output'])

    # Add rows to key_statistic_df for a model named "human" that has a key_statistic of True if and only if human_coded == 1.
    # There should be one row for each unique 'case_name', and any current row with 'case_name' can be used to generate the new row,
    # since human_coded should have the same value for all rows with the same 'case_name'
    # The 'llm_model' column should be set to "human", the 'token_limit' column should be set to 0, the 'cot' column should be set to False,
    # the 'few_shot' column should be set to False, and the 'ground_truth' column and 'case_name' column should be the same
    # as in the row used to generate the new row
    # Create new dataframe to hold rows to add
    # Duplicate the DataFrame
    new_rows_to_add = key_statistic_df.copy()

    # Apply the necessary modifications
    new_rows_to_add['llm_model'] = "human"
    new_rows_to_add['token_limit'] = 0
    new_rows_to_add['cot'] = False
    new_rows_to_add['few_shot'] = False
    new_rows_to_add['key_statistic'] = new_rows_to_add['human_coded'] == 1

    # Remove duplicates
    new_rows_to_add = new_rows_to_add.drop_duplicates(subset='case_name')

    # Add the rows in new_rows_to_add to key_statistic_df
    key_statistic_df = pd.concat([key_statistic_df, new_rows_to_add]).reset_index(drop=True)

    
    # Group the DataFrame by 'case_name', 'llm_model', 'token_limit', 'cot', 'few_shot', and 'ground_truth'
    # and aggregate the 'key_statistic' column by taking the max
    key_statistic_df = key_statistic_df.groupby(['case_name', 'llm_model', 'token_limit', 'cot', 'few_shot', 'ground_truth']).agg({'key_statistic': 'max'})
    key_statistic_df = key_statistic_df.reset_index()

    # Create is_correct column and fill it.
    # An answer is considered correct if ground_truth == 1 and key_statistic == True, or if ground_truth == 0 and key_statistic == False
    key_statistic_df['is_correct'] = (key_statistic_df['ground_truth'] == 1) & (key_statistic_df['key_statistic'] == True) | (key_statistic_df['ground_truth'] == 0) & (key_statistic_df['key_statistic'] == False)
    
    # Create true_positive column and fill it.
    # A true positive is when ground_truth == 1 and key_statistic == True
    key_statistic_df['true_positive'] = (key_statistic_df['ground_truth'] == 1) & (key_statistic_df['key_statistic'] == True)

    # Create false_positive column and fill it.
    # A false positive is when ground_truth == 0 and key_statistic == True
    key_statistic_df['false_positive'] = (key_statistic_df['ground_truth'] == 0) & (key_statistic_df['key_statistic'] == True)

    # Create true_negative column and fill it.
    # A true negative is when ground_truth == 0 and key_statistic == False
    key_statistic_df['true_negative'] = (key_statistic_df['ground_truth'] == 0) & (key_statistic_df['key_statistic'] == False)

    # Create false_negative column and fill it.
    # A false negative is when ground_truth == 1 and key_statistic == False
    key_statistic_df['false_negative'] = (key_statistic_df['ground_truth'] == 1) & (key_statistic_df['key_statistic'] == False)

    # Calculate percentage of correct answers for each combination of llm_model, token_limit, cot, and few_shot
    accuracy_df = key_statistic_df.groupby(['llm_model', 'token_limit', 'cot', 'few_shot']).agg({'is_correct': ['count', 'sum']})
    accuracy_df.columns = ['total', 'correct']
    accuracy_df['percent_correct'] = accuracy_df['correct'] / accuracy_df['total']
    accuracy_df = accuracy_df.reset_index()

    # Calculate precision (number of true positives / (number of true positives + number of false positives))
    # Convert 'true_positive' and 'false_positive' to integer for calculation
    key_statistic_df['true_positive'] = key_statistic_df['true_positive'].astype(int)
    key_statistic_df['false_positive'] = key_statistic_df['false_positive'].astype(int)

    # Group by 'llm_model', 'token_limit', 'cot', 'few_shot'
    grouped = key_statistic_df.groupby(['llm_model', 'token_limit', 'cot', 'few_shot'])
    precision_df = grouped.apply(calculate_precision).reset_index()
    precision_df.columns = ['llm_model', 'token_limit', 'cot', 'few_shot', 'precision']
    print(precision_df)

    # Calculate recall (true positives / (true positives + false negatives))
    # Convert 'true_positive' and 'false_negative' to integer for calculation
    key_statistic_df['true_positive'] = key_statistic_df['true_positive'].astype(int)
    key_statistic_df['false_negative'] = key_statistic_df['false_negative'].astype(int)

    # Group by 'llm_model', 'token_limit', 'cot', 'few_shot' again
    grouped = key_statistic_df.groupby(['llm_model', 'token_limit', 'cot', 'few_shot'])
    recall_df = grouped.apply(calculate_recall).reset_index()
    recall_df.columns = ['llm_model', 'token_limit', 'cot', 'few_shot', 'recall']

    # Create summary by merging accuracy_df, precision_df, and recall_df by 'llm_model', 'token_limit', 'cot', and 'few_shot'
    summary = pd.merge(accuracy_df, precision_df, on=['llm_model', 'token_limit', 'cot', 'few_shot'])
    summary = pd.merge(summary, recall_df, on=['llm_model', 'token_limit', 'cot', 'few_shot'])
    print(summary)

    # Calculate F1 score (2 * precision * recall / (precision + recall))
    summary['f1_score'] = 2 * summary['precision'] * summary['recall'] / (summary['precision'] + summary['recall'])



    # For each row in summary, iterate through key_statistic_df to see if there's a row with the same values in
    # llm_model, token_limit, cot, and few_shot, which also has ground_truth == 0. If so, add it to a new df modified_summary
    modified_summary = pd.DataFrame(columns = ['llm_model', 'token_limit', 'cot', 'few_shot', 'total', 'correct', 'percent_correct', 'precision', 'recall', 'f1_score'])
    for index, row in summary.iterrows():
        # Get a subset of key_statistic_df where the values in llm_model, token_limit, cot, and few_shot match the values in the current row
        subset = key_statistic_df[(key_statistic_df['llm_model'] == row['llm_model']) & (key_statistic_df['token_limit'] == row['token_limit']) & (key_statistic_df['cot'] == row['cot']) & (key_statistic_df['few_shot'] == row['few_shot'])]
        # Print the value of ground_truth for all rows in subset
        # print(subset['ground_truth'])
        # If there is any row in subset with ground_truth == 0 (this is to make sure we're including cases with both negatives and
        # positives)...
        if 0 in subset['ground_truth'].values:
            # Then add row to modified_summary
            modified_summary = modified_summary._append(row, ignore_index = True)

    print(modified_summary)
    print(accuracy_df)

    # Add a row to modified_summary with the following values:
    #  llm_model = 'random_forest'
    #  token_limit = 0
    #  cot = False
    #  few_shot = False
    #  total = 200
    #  correct = 100
    #  percent_correct = 0.64
    #  precision = 0.64
    #  recall = 0.64
    #  f1_score = 0.63
    new_row = pd.DataFrame({
    'llm_model': ['random_forest'],
    'token_limit': [0],
    'cot': [False],
    'few_shot': [False],
    'total': [200],
    'correct': [100],
    'percent_correct': [0.64],
    'precision': [0.64],
    'recall': [0.64],
    'f1_score': [0.63]
    })

    modified_summary = pd.concat([modified_summary, new_row], ignore_index=True)

    

    # Output modified_summary to an Excel file named accuracy_statistics.xlsx
    accuracy_filepath = r'G:/My Drive/Computational/accuracy_statistics.xlsx'
    modified_summary.to_excel(accuracy_filepath, index = False)

    generate_graph(modified_summary, "G:/My Drive/Computational/accuracy_graph.png")
    generate_graph(modified_summary, "G:/My Drive/Computational/f1_graph.png", statistic='f1_score', statistic_label='F1 Score')
    generate_graph(modified_summary, "G:/My Drive/Computational/precision_graph.png", statistic='precision', statistic_label='Precision')
    generate_graph(modified_summary, "G:/My Drive/Computational/recall_graph.png", statistic='recall', statistic_label='Recall')

    
    generate_graph_with_characteristic_as_x_axis(modified_summary, "G:/My Drive/Computational/f1_by_cot.png", 
                                                 statistic='f1_score', statistic_label='F1 Score', characteristic='cot')
    
    generate_graph_with_characteristic_as_x_axis(modified_summary, "G:/My Drive/Computational/f1_by_few_shot.png", 
                                                 statistic='f1_score', statistic_label='F1 Score', characteristic='few_shot')

    




evaluate_gpt_results(df_filepath=r'G:/My Drive/Computational/gpt_results_final.xlsx')


def token_length_statistics():

    df = load_gpt_results()

    # Reload the annotated dataframe from Excel file
    annotated_df = pd.read_excel(r'G:\My Drive\Computational\gpt_output_quoted_substrings_dictionary_annotated.xlsx')



    # annotated_df contains the following columns:
    # quote: The quote from the case.
    # correct: Whether the quote refers to the rule against surplusage, making the language model's assessment correct (1 if correct, 0 if not).

    # reload the data
    gpt_results_df = load_gpt_results()

    substring_dictionary = construct_dictionary_from_gpt_output_quoted_substrings(df)

    calculate_false_positive_rate(gpt_results_df, substring_dictionary, annotated_df)



    # Load annotated dataframe from Excel file
    annotated_df = pd.read_excel(r'G:\My Drive\Computational\gpt_output_quoted_substrings_dictionary_annotated.xlsx')


    # Load cases
    cases = load_case_data()

    # Create a list containing the opinion text from each case
    list_of_lists_of_opinion_texts = [case['Casebody Opinions Text'] for case in cases.values()]

    # For each text in each list in opinion_texts (which is a list of lists of strings), split by newline, and add to a new list
    opinion_texts = []
    for list_of_opinion_texts in list_of_lists_of_opinion_texts:
        for opinion_text in list_of_opinion_texts:
            opinion_texts.append(opinion_text.split('\n'))

    # Add a column containing the paragraph from the case that the quote came from to df
    annotated_df = add_paragraph_from_case_to_df(annotated_df, opinion_texts)

    # Save df to an Excel file
    with pd.ExcelWriter(r'G:\My Drive\Computational\gpt_output_quoted_substrings_dictionary_annotated_with_paragraphs.xlsx') as writer:
        annotated_df.to_excel(writer, index=False)

    # Count the number of unique values in the substring_dictionary and print the result
    print(len(set(substring_dictionary.values())))

    # Output the unique values in the substring_dictionary to an Excel file in random order
    with pd.ExcelWriter(r'G:\My Drive\Computational\gpt_output_quoted_substrings.xlsx') as writer:
        pd.DataFrame(list(set(substring_dictionary.values()))).sample(frac=1).to_excel(writer, index=False)

    # Save df to an Excel file
    with pd.ExcelWriter(r'G:\My Drive\Computational\gpt_results_with_statistics.xlsx') as writer:
        df.to_excel(writer, index=False)

    # Upload human-coded results from JSON file as a dataframe
    human_coded_df = pd.read_json(r'G:\My Drive\Computational\canon_quotes_with_case_info_and_best_match_bert.json')

    # Change the CaseName column in human_coded_df to case_name
    human_coded_df = human_coded_df.rename(columns={'CaseName': 'case_name'})

    # Compare the GPT results against the human-coded results
    merged_df = compare_gpt_results_against_human_coded_results(df, human_coded_df)

    # Print number of rows in merged_df
    print(len(merged_df))

    analyze_gpt_results(merged_df, df)

    # Save merged_df to an Excel file
    with pd.ExcelWriter(r'G:\My Drive\Computational\gpt_results_with_statistics_and_human_coded_results.xlsx') as writer:
        merged_df.to_excel(writer, index=False)

    # Calculate the key statistic and then summarize it
    df = calculate_key_statistic(df)
    print(df)

    summary = summarize_key_statistic(df)
    print(summary)

    # Generate a graph of the summary, where each llm_model is a different colored line, token_limit is on the x-axis, 
    # and percentage is on the y-axis
    # Use matplotlib to generate the graph

    # Generate the graph
    fig, ax = plt.subplots()
    for llm_model, group in summary.groupby('llm_model'):
        ax.plot(group['token_limit'], group['percentage'], label=llm_model)

    # Set the title and axis labels
    ax.set_title('True Positive Rate')
    ax.set_xlabel('Token Limit')
    ax.set_ylabel('Percentage')

    # Add a legend
    ax.legend()

    # Show the graph
    plt.show()

    # Save the graph
    fig.savefig(r'G:\My Drive\Computational\true_positive_rate.png')

                
