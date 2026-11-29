# The Datasets Used in This Repo

As described in `./README`, this codebase uses the Recognizing Textual Entailment dataset collected by Snow et al., with gold standard annotations created by Dagan et al. (2006),  for use with the logistic regression implementation.

The RTE dataset contains both annotations from non-experts and gold standard annotations on 800 items. There are 164 non-expert annotators in total, with each item having annotations from ten annotators. The items in question are sentence pairs: the *text* and *hypothesis*. Annotators were asked to state whether the hypothesis was entailed by the text, with their answer becoming the "annotation". Entailment is represented by a 1, and a lack of entailment by a 0.

The non-expert annotators were workers that were part of Amazon's Mechanical Turk system. The MTurk system is an online crowdsourcing marketplace that allows individuals and organizations to pay many human workers to perform large scale tasks that would be hard to automate with computers, such as data annotation.

The raw RTE data can be found at https://slpl.science.uva.nl/CollectiveAnnotation/Data/RTE-annotations.csv. The columns of the CSV are as follows: the unique Amazon ID of the worker who produced the annotation, the item number of the item being annotated, the non-expert annotation given for the item, and the gold standard annotation for the item.

## Loading The Dataset

As stated in `./README.md`, I did not commit any datasets to this repo. Regardless, the code expects the RTE dataset CSV to be inside `./data/raw/rte_data/`. The code expects there to a CSV file inside that folder with a header row of `Annotator,Item,Category,Gold`. The data types of those columns are expected to be as follows: unique strings, non-negative unique integers, entries of either 0 or 1, and entries of either 0 or 1.

This codebase also has code to load another dataset of flight data (description of data and download link can be found here: https://www.lunadong.com/fusionDataSets.htm). I was originally considering using this data, before I realized it would have been very hard to work with. If I had chosen this dataset, I would have worked on more data normalization than machine learning, as that dataset included many different datetime formats (and datetimes are the majority of the data) and had many incomplete rows. Once I realized this, I pivoted towards using the RTE dataset instead.