# Importing Data

Flight data is not committed because it is big. You can find data here: https://www.lunadong.com/fusionDataSets.htm. When I downloaded the data, I had no permissions whatsoever in regards to the files. I fixed this by running `chmod -R u+r flight_truth` and `chmod -R u+r clean_flight` from the directory where I downloaded the data. The data is tab separated txt files that can be decoded with latin-1.

Ultimately, it turned out that using the flight data would have turned this into a data normalization project instead of an ML project. As such, I have pivoted to using RTE data described here: https://slpl.science.uva.nl/CollectiveAnnotation/Data/readme.txt.