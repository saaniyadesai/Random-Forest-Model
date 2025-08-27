> *The following script was submitted in part fulfilment of the requirements for the degree of Master of Science (Bioinformatics) at the University of Glasgow.*

# Random Forest Model 
This script was created to clean and process the data from the VIS Atlas HBV database and apply a random forest model to classify viral integration sites as true or false. 

Running the script with the flag --data allows the user to calculate features for any other dataset in the following format:
- genomic coordinates reported using the hg38 genome build (the script will convert them to hg19) 
- the dataset is a .tsv file: 
  - 'Chromosome'\t'Start'\t'End'\t

## Description
This script was used to:  
1. process raw VIS Atlas integration sites by converting them from the hg38 genome build to the hg19 genome build using Python's CrossMap version 0.7.3
2. generate a chromosomally stratified set of false integration sites 
3. add in biological feature annotations using data extrapolated from the UCSC table browser's collection of genomic feature datasets, the COSMIC database, and the HumCFS database for fragile sites 
4. add in QC metrics (site depth, number of supporting reads, number of matching sequences), and adding weight to them if they are above the 0.25 quartile
5. training a random forest classifier on this data 
6. saving this trained model as a .pkl file for downstream use

## Environment
The script is run using a conda environment which can be installed by navigating to the Random_Forest_Model directory and running the following commands: 

```bash
conda env create -f environment.yml
conda activate RFM 
```

## Structure 
The structure of the folder originally is as follows: 

```markdown
    Random_Forest_Model/
    ├── feature_datasets/
    │   ├── fragilesites.tsv
    │   └── oncogenes.tsv
    ├── raw_data/
    │   └── raw_VISATLAS.csv
    ├── 1_process_data.py
    ├── 2_random_forest_model_development.py
    ├── 3_model.py
    ├── environment.yml
    ├── process_data_functions.py
    └── README.md
```

## Test data:
the raw data from the VIS Atlas database is used as test data and is saved as Random_Forest_Model/raw_data/raw_VISATLAS.csv 

## process_data.py: 
- pulls functions from process_data_functions.py 
- creates the following folders 
  - data
  - reference_files
  - logs 
- downloads reference files to the reference_files folder
- gets and cleans raw data 
- converts hg38 coordinates to hg19 coordiantes, generates an unMapped_sites.bed file to note all the locations that could not be converted 
- generates false sites (takes around an hour for the ~12,000 sites in the VIS Atlas database)
- downloads genomic feature files to the feature_datasets folder 
- extracts genomic data 
- calculates GC content 
- generates QC metrics (example: SupportingReads):
  - true sites: np.clip(np.random.normal(250, 175, is_valid.sum()).astype(int), 0, None)
  - false sites: np.clip(np.random.normal(75, 70, is_invalid.sum()).astype(int), 0, None)
- normalizes these metrics 
- saves the annotated data 

## random_forest_model_development.py
- this script and model.py effectively do the same thing, but this script shows the logic behind cleaning the data and running the model 
- outputs the ROC curve and confusion matrix 
- outputs a decision tree for the part of the first choice to visualize how classification decisions are made 
- also outputs a feature importances graph, which the pipeline model does not do 

## model.py
- this is the script which outputs the pipeline.pkl file that can be used for downstream model use
- outputs only the ROC curve and confusion matrix 

After running the scripts in order of: 
- 1_process_data.py
- 2_random_forest_model_development.py
- 3_model.py

The structure should look like this: 

```markdown
    Random_Forest_Model/
    ├── data/
    │   └── integration_site_data.csv
    ├── feature_datasets/
    │   ├── cpgIslandExtUnmasked.txt
    │   ├── fragilesites.tsv
    │   ├── hg19.fa
    │   ├── hg19.fai
    │   ├── microsat.txt
    │   ├── oncogenes.tsv
    │   ├── polyDb.txt
    │   └── rnaCluster.txt
    ├── figures/
    │   ├── confusion_matrix.png
    │   ├── decision_tree.png
    │   ├── features.png
    │   └── ROC_curve.png
    ├── logs/
    │   ├── 1_process_data_log.log
    │   ├── 2_random_forest_model_development_log.log
    │   └── 3_model_log.log
    ├── raw_data/
    │   ├── hg19_integration_sites.bed
    │   ├── raw_bed.bed
    │   ├── raw_VISATLAS.csv
    │   └── unMapped_sites.bed
    ├── reference_files/
    │   ├── hg19-blacklist.v2.bed
    │   ├── hg19.chrom.sizes
    │   ├── hg38ToHg19.over.chain
    │   ├── wgEncodeCrgMapabilityAlign100mer.bed
    │   └── wgEncodeCrgMapabilityAlign100mer.bigWig
    ├── 1_process_data.py
    ├── 2_random_forest_model_development.py
    ├── 3_model.py
    ├── annotated_integration_data.csv
    ├── environment.yml
    ├── pipeline.pkl
    ├── process_data_functions.py
    └── README.md
```
