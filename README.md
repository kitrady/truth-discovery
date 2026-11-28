# truth-discovery

I am gonna start drafting my report in the README so that I don't have to leave my IDE when I want to write down report related thoughts.

## Findings

Appproach 1: just set missing values to neutral

I messed this up at first because I thought the input values would work if they were still on original 0 to 1 scale and 0.5 was neutral. That's not how the math works. Despite this, I still had 88.75% accuracy when training and testing on all the data. The accuracy of the non-experts, when you just take the majority answer (according to the paper) is 89.7%. So pretty good for messing it up so badly.

I realized my mistake and corrected it. 0 is now neutral. Now I have 94.5% accuracy. This beats the 89.7% of the raw data. However, the authors of the paper achieved 93% accuracy with their method, and they used 20-fold cross validation.

## What I learned
- pandas, I have never used this library before
- academic terms for the things I was doing over the summer
- log reg in more detail
- how to work with datasets and how to read papers and stuff

## References
In addition to the references sent to me, I have also used ChatGPT.

I have used chatgpt to help me figure out where to start, as this project is quite the mindset shift compared to the work I was doing for my internship that this is based off of. Now the goal is no longer to produce results, its to produce findings and evidence of learning.

I have also re-enabled AI based autocomplete in my IDE, as this is how I normally code (some of the very first code I wrote was in the PyCharm IDE, and I have always had AI autocomplete turned on). I think this feature will be especially helpful, as I have to use pandas for the first time for this project. The LLM based autocomplete is usually, but not always correct, so using it will be a good learning opportunity. If it suggests something I am completely unfamiliar with, I will be forced to look into what it is suggesting, and see why that works (or maybe doesn't work). If it does suggest something I am familiar with, it will be practice in reinforcing my skills, as I will either say "yes that is what I meant to use" or "no, that's not what I want: here's how its wrong and here's how I need to change it". I think this is an effective way to learn a new library, as you get introduced to new functions in the exact moments they are (most likely) relevant. This means I will better remember what functions are helpful in what use cases and the nuances of how the function works.

potential data sets
- https://slpl.science.uva.nl/CollectiveAnnotation/Data/readme.txt
- https://www.lunadong.com/fusionDataSets.htm
- https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/BPCDH5

papers
- https://arxiv.org/pdf/1503.00303
- https://dl.acm.org/doi/pdf/10.1145/3397271.3401112
- https://aclanthology.org/D08-1027.pdf

other sources
- https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.read_csv.html
- https://www.geeksforgeeks.org/python/enum-in-python/