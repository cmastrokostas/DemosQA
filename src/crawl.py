import os
import json
import timeit
import time
import praw

from pathlib import Path
from itertools import product
from tqdm import tqdm
from src.config import *
from src.utils import *
from src.process import *


# Initiate Reddit object.
reddit = praw.Reddit(
    client_id = reddit_client_id,
    client_secret = reddit_client_secret,
    user_agent = reddit_user_agent
)


def greece_crawl():
    """
    Function that crawls the r/greece subreddit's posts 
    querying the question category with several keywords and time intervals.
    """

    # Specify the target subreddit.
    subreddit = reddit.subreddit('greece')

    # Load the keywords.
    keywords = {}
    with open(keywords_path, 'r', encoding = 'utf-8') as f: 
        keywords = json.load(f)

    # Search for posts in the questions category of the subreddit using the keywords list and sort/time filters.
    for keyword in tqdm(keywords['keywords'], desc = 'Keywords crawled'):
        for filter_sort, time_filter in product(['top', 'hot', 'relevance', 'comments', 'new'], ['all', 'year', 'month', 'week']):

            # Set output directory.
            output_path = os.path.join('json_data', 'week')
            
            # Create a list with the ids of the previously retrieved posts.
            ids_list = os.listdir(output_path)
            
            start = timeit.default_timer()
            posts = list(subreddit.search(query = keyword, limit = None, sort = filter_sort, time_filter = time_filter))

            # Iterate through the retrieved posts.
            for post in tqdm(posts, desc = f'Processing posts for keyword: {keyword}, time filter: {time_filter} and sort filter: {filter_sort}.'):

                # Check if a post is text-only, has at least 5 upvotes, is not marked as nsfw, is a question category post and has not already been retrieved.
                if post.is_self == True and post.score >= 5 and not post.over_18 and post.link_flair_text == ':zz_question: ερωτήσεις/questions' and f'{post.id}.json' not in ids_list:

                    # Initiate two empty dictionaries for the post and its comments.
                    post_dict, top_comment_dict = {}, {}

                    # Sort the comments of each post using the 'top' filter and remove any MoreComments objects.
                    post.comment_sort = 'top'
                    post.comments.replace_more(limit = 0)
                    comments = post.comments

                    # Get the top 10 post comments.
                    top_comments = comments[:10]

                    # Check if a post has at least 5 comments and the top comment has a score >= 5.
                    if len(top_comments) >= 5 and post.comments[0].score >= 5:

                        # Add the top comments, their ids, text and score to a dictionary.
                        for i, comment in enumerate(top_comments):
                            top_comment_dict[i] = {'comment_id': comment.id, 'answer': comment.body, 'score': comment.score}

                        # Create a dictionary that contains the question, its unique id, the creation timestamp and the top answers.
                        post_dict  = {
                            'id': post.id,
                            'title': post.title,
                            'question': post.selftext,
                            'timestamp': post.created_utc,
                            'top_comments': top_comment_dict
                        }

                        # Save the dictionary to a .json file.
                        Path(output_path).mkdir(parents = True, exist_ok = True)
                        write_json(post_dict, os.path.join(output_path, f'{post.id}.json'))

            end = timeit.default_timer()
            processing_time = end - start

            # If the processing time is less than two seconds, sleep for the remaining duration.
            if processing_time < 2.0:
                time.sleep(2.0 - processing_time)

    return


def greek_reddit_crawl():
    post_ids = process_greekreddit()

    # Set output directory.
    output_path = os.path.join('json_data', 'greek_reddit')

    for post_id in tqdm(post_ids, desc = 'Retrieving GreekReddit original posts and their comments.'): 
        # reddit being your logged in instance with praw

        post = reddit.submission(id = post_id)

        # Sort the comments of each post using the "top" filter and remove any MoreComments objects.
        post.comment_sort = "top"
        post.comments.replace_more(limit = 0)
        comments = post.comments

        start = timeit.default_timer()

        # Check if a post is text-only, has at least 5 upvotes and is not marked as nsfw.
        if post.is_self == True and post.score >= 5 and not post.over_18:

            # Initiate two empty dictionaries for the post and its comments.
            post_dict, top_comment_dict = {}, {}

            # Get the top 10 comments of a post.
            top_comments = comments[:10]

            # Check if a post has at least 5 comments and the top comment has a score >= 5.
            if len(top_comments) >= 5 and post.comments[0].score >= 5:

                # Add the top comments, their ids, text and score to a dictionary.
                for i, comment in enumerate(top_comments):
                    top_comment_dict[i] = {'comment_id': comment.id, 'answer': comment.body, 'score': comment.score}

                # Create a dictionary that contains the question, its unique id, the creation timestamp, the top answers.
                post_dict  = {
                    'id': post.id,
                    'title': post.title,
                    'question': post.selftext,
                    'timestamp': post.created_utc,
                    'top_comments': top_comment_dict,
                }

                # Save the dictionary to a .json file.
                Path(output_path).mkdir(parents = True, exist_ok = True)
                write_json(post_dict, os.path.join(output_path, f'{post.id}.json'))
        end = timeit.default_timer()
        processing_time = end - start

        # If the processing time is less than two seconds, sleep for the remaining duration.
        if processing_time < 2.0:
            time.sleep(2.0 - processing_time)

    return
