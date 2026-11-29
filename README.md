# truth-discovery

This repo implements logistic regression and uses it to learn the Recognizing Textual Entailment (RTE) dataset collected by Snow et al. for their paper *Cheap and Fast — But is it Good? Evaluating Non-Expert Annotations for Natural Language Tasks* (2008), with the gold standard annotations created by Dagan et al. (2006).

This was done as a final project for Northwestern University's *CS 349: Machine Learning* course. It is meant to be an extension of the work I did for [Verifact Markets](https://verifact.markets/) while employed by [Positron Capital Management](https://www.positroncm.com/) in the summer of 2026; I designed the foundation of an evidence evaluation system to produce confidence values for claims. The system leveraged LLM analysis of evidence to calculate concrete confidence values from qualitative evidence, and featured tunable parameters alongside comprehensive error reports.

This project is meant to be a second attempt at solving the broader problem I was considering for Verifact Markets. I utilized logistic regression, an ML model we learned as part of the course, to solve a greatly simplified form of the problem I previously worked on. My intent was to better understand how proper ML models and techniques could be used to solve the problem I was focused on over the summer.


## The Goal and Process

Instead of taking textual evidence from multiple sources as input and producing percentage confidence values in claims as output, I considered a greatly simplified task that shares the same core intent: given binary categorizations of an item (whether a claim is true or false) from multiple sources, output a binary prediction of what category that item belongs to (a prediction of whether the claim is true or false).

I accomplished this by using logistic regression to learn the RTE dataset. The RTE dataset contains annotations (categorizations of items) from many non-expert annotators on many items. The items in question were sentence pairs: the *text* and *hypothesis*. Annotators were asked to state whether the hypothesis was entailed by the text. 

To form the input data for logistic regression, I considered each item to be a different example and the annotations from the annotators to be the features. In the original dataset, entailment was represented as 1 and lack of entailment was represented as 0. For logistic regression to work, I mapped annotations of 0 to -1 and kept annotations of 1 as is. Additionally, my reframing of the data made clear that not every annotator provided an annotation for every item, so a lack of annotation was represented as 0. These values would ensure the logistic regression would work as intended. The true labels needed to train the logistic regression model were formed from the gold standard annotations.

## The Results

The repo performs two rounds of training when run: one round on the whole data set, and one round of 20-fold cross validation. For detailed analysis of results, see the PDF of this project's final report at file path (because hopefully I remember to put the final report in here). In summary, the logistic regression outperforms the "wisdom of the crowd" given by the annotators in the data set, and is on par with the performance achieved by Snow et al. in their paper *Cheap and Fast — But is it Good? Evaluating Non-Expert Annotations for Natural Language Tasks* (2008). I would consider this a successful proof of concept for a potential alternate version of the system I produced for Verifact Markets.

## Using This Repo

If you would like to reproduce my results for yourself, there are several steps you must accomplish. First, download the repo and install the dependencies via the uv Python package manager. Next, you must download the RTE dataset from https://slpl.science.uva.nl/CollectiveAnnotation/Data/, as I did not commit any datasets to the repo. Then, place the CSV of RTE data in `./data/raw/rte_data`. Finally, run `main.py` to see both statistics about the dataset and accuracies of the logistic regression model predictions printed to standard out.

If you would like to train and run this logistic regression model on different data that is identical in structure to the RTE data (including the CSV header row), simply place a csv of that data in the location specified above. If you would like to train and run this logistic regression model on different data that is similar but not identical to the RTE data, you can accomplish this with some minor edits to the codebase. Feel free to make those edits locally or in a fork of this repo.

To better understand how this repo handles its datasets, please see `./data/README.md`. To better understand how this repo is structured, start exploring the codebase from main.py.

## Citations

I will put formal citations here once I finish them for the final report.