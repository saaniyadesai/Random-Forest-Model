# ======================================= SET UP ======================================= #
# --------------------------- import libraries  --------------------------- #
import pandas as pd
import numpy as np
import pybedtools
import pysam

import argparse
import logging 
from pathlib import Path

# import functions
from process_data_functions import *

# --------------------------- use ArgParse to get the initial file --------------------------- #
# instantiating ArgumentParser object
parser = argparse.ArgumentParser(
    description='This script is used to clean HBV integration site data and convert it from hg38 to hg19 genomic coordinates. This script then adds in features and QC metrics for downstream machine learning',
    formatter_class= argparse.ArgumentDefaultsHelpFormatter)

# adding arguments 
parser.add_argument('--data', required=False, help = 'Path to the raw integration site data. If left empty, the script will use the test data (Random_Forest_Model/raw_data/raw_VISATLAS.csv)')

# assign each argument to the args variable to use in the script
args = parser.parse_args()
raw_integration_site_data = args.data

# --------------------------- directory paths --------------------------- #
base_dir = Path.home() / 'Random_Forest_Model'

raw_data_path = base_dir / 'raw_data'
feature_dataset_path = base_dir / 'feature_datasets'

# paths to create 
reference_file_path = base_dir / 'reference_files'
reference_file_path.mkdir(parents=True, exist_ok=True)

data_dir = base_dir / 'data'
data_dir.mkdir(parents=True, exist_ok=True)

log_dir = base_dir / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)

# --------------------------- set up log  --------------------------- #
logger = logging.getLogger()
logger.setLevel(logging.INFO)

log_path = log_dir / '1_process_data_log.log'

if not logger.hasHandlers(): 
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter('%(levelname)s - %(asctime)s - %(message)s'))
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

# --------------------------- get reference files  --------------------------- #
reference_urls = {
    'Blacklist': 'https://raw.githubusercontent.com/Boyle-Lab/Blacklist/master/lists/hg19-blacklist.v2.bed.gz',
    'Genome': 'ftp://hgdownload.cse.ucsc.edu/goldenPath/hg19/bigZips/hg19.chrom.sizes',
    'liftOver': 'ftp://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToHg19.over.chain.gz', 
    'Mappability': 'ftp://hgdownload.soe.ucsc.edu/goldenPath/hg19/encodeDCC/wgEncodeMapability/wgEncodeCrgMapabilityAlign100mer.bigWig' 
}

reference_data_files = download_features(reference_urls, reference_file_path, logger)

# ======================================= PROCESS RAW DATA  ======================================= #
# --------------------------- get and clean data  --------------------------- #
# raw_csv file path
if args.data:
    raw_csv = Path(args.data)
else:
    raw_csv = raw_data_path / 'raw_VISATLAS.csv'
logger.info(f'Input data found at: {raw_csv}')

# BED file conversion file path
raw_bed_file = raw_data_path / 'raw_bed.bed'

# generate BED file if it does not exist already 
if not raw_bed_file.exists():
    # read csv file 
    df = pd.read_csv(raw_csv, names=['chrom', 'start', 'end'], skiprows=1)
    df.dropna()

    # save as BED file 
    df.to_csv(raw_bed_file, sep='\t', index=False, header=False)

    # log path 
    logger.info(f'BED file saved at: {raw_bed_file}')
else:
    logger.info(f'BED file at: {raw_bed_file} already exists.') 

# --------------------------- convert hg38 to hg19  --------------------------- #
# file paths 
liftover_file = reference_data_files['liftOver']
input_bed = raw_bed_file
output_bed = raw_data_path / 'hg19_integration_sites.bed'
unmap_file = raw_data_path / 'unMapped_sites.bed'

# run crossmap if the output file does not exist already
if not output_bed.exists():
    run_crossmap(liftover_file, input_bed, output_bed, unmap_file, logger)
else:
    logger.info(f'coordinates for {input_bed} already converted to hg19: {output_bed} already exists.') 

# --------------------------- generate false sites  --------------------------- #
# define path to the processed data with false integration sites
processed_data_path = data_dir /  'integration_site_data.csv'

# generate the false sites if the data does not already exist
if not processed_data_path.exists():
    # file paths
    true_sites = pybedtools.BedTool(output_bed)

    # get reference files 
    blacklist = pybedtools.BedTool(reference_data_files['Blacklist'])
    mappability_file = pybedtools.BedTool(reference_file_path / 'wgEncodeCrgMapabilityAlign100mer.bed')
    genome_file = reference_file_path / 'hg19.chrom.sizes'

    # window to exclude 
    excluded_sites = true_sites.slop(b=10000, g=genome_file).cat(blacklist, postmerge=True)

    # get false sites
    true_parts, false_parts = get_false_sites(
        true_sites, mappability_file, genome_file, excluded_sites, logger
        )

    df_true = pd.concat(true_parts, ignore_index=True)
    df_false = pd.concat(false_parts, ignore_index=True)

    # add validation
    df_true['Validation'] = 1
    df_false['Validation'] = 0

    # combine all
    df_all = pd.concat([df_true, df_false], ignore_index=True)

    # save to new csv 
    df_all = df_all.rename(columns={'chrom': 'Chromosome', 'start': 'Location'})
    df_all = df_all[['Chromosome', 'Location', 'Validation']]

    # save the processed data to a new directory
    df_all.to_csv(processed_data_path, index=False)
else:
    logger.info(f'false sites generated at: {processed_data_path} already exists.')

# ======================================= ADD FEATURE ANNOTATIONS  ======================================= #
# --------------------------- URLs for files from UCSC Table Browser --------------------------- #

# define each feature and the urls needed to wget 
feature_urls = {
    'CpG': 'ftp://hgdownload.cse.ucsc.edu/goldenPath/hg19/database/cpgIslandExtUnmasked.txt.gz',
    'PolyA': 'ftp://hgdownload.cse.ucsc.edu/goldenPath/hg19/database/polyaDb.txt.gz',
    'GeneBounds': 'ftp://hgdownload.cse.ucsc.edu/goldenPath/hg19/database/rnaCluster.txt.gz', 
    'Microsat': 'ftp://hgdownload.cse.ucsc.edu/goldenPath/hg19/database/microsat.txt.gz', 
    'hg19': 'ftp://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz'
}

# --------------------------- integration site data --------------------------- #
# get the integration data and validation 
integration_data = pd.read_csv(processed_data_path)

# check the format of the Chromosome column
integration_data['Chromosome'] = integration_data['Chromosome'].str.replace(r'\s+', '', regex=True)

# drop na values and convert to integer
integration_data[['Location', 'Validation']] = integration_data[['Location', 'Validation']].astype(int)

# --------------------------- oncogene data --------------------------- #
# get the oncogene data from the Genome Location column in cosmic tsv 
oncogene_data_path = feature_dataset_path / 'oncogenes.tsv'
cosmic = pd.read_csv(oncogene_data_path, sep='\t', usecols=['Genome Location'])

# reconfigure the values in the Genome Location column to be split into chromosome number and location 
cosmic[['Chromosome', 'Location']] = cosmic['Genome Location'].str.split(':', expand=True)
cosmic['Chromosome'] = 'chr' + cosmic['Chromosome'].astype(str)

cosmic[['Start', 'End']] = cosmic['Location'].str.split('-', expand=True)

cosmic = cosmic.drop(['Genome Location', 'Location'], axis=1)

# clean data 
cosmic = clean_tsv_start_end(cosmic)

# --------------------------- fragile site data --------------------------- #
# get the fragile site data from tsv 
fragile_site_data_path = feature_dataset_path / 'fragilesites.tsv'
fragilesites = pd.read_csv(fragile_site_data_path, sep='\t', usecols=[0, 1, 2], names=['Chromosome', 'Start', 'End'])

# clean data 
fragilesites = clean_tsv_start_end(fragilesites)

# ======================================= RUN SCRIPT ======================================= #
# set path to output file location
annotated_data_path = base_dir / 'annotated_integration_data.csv'

if not annotated_data_path.exists():
    # --------------------------- add features --------------------------- #
    logger.info('--------------------------- starting run ---------------------------')

    # download and get data 
    data_files = download_features(feature_urls, feature_dataset_path, logger)

    # log the time to process 
    total_seconds = len(integration_data) * 0.017
    minutes = int(total_seconds // 60)
    seconds = int(round(total_seconds % 60))
    logger.info(f'processing the data at {processed_data_path} will take approximately {minutes} minutes, {seconds} seconds to complete.')

    # load features 
    genomic_features = load_feature_data(data_files)

    # annotate data 
    window_threshold = 5000
    annotated_data = annotate_integration_data(integration_data, genomic_features, window_threshold, logger, {'Oncogene': cosmic, 'FragileSites': fragilesites}).copy()

    # calculate sequence and the GC content around the site
    fasta = pysam.FastaFile(str(data_files['hg19']))
    def get_seq_and_gc(row):
        return pd.Series(get_sequence_gc_content(fasta, row['Chromosome'], row['Location'], window=1000), index=['Sequence', 'GCContent'])

    annotated_data[['Sequence', 'GCContent']] = annotated_data.apply(get_seq_and_gc, axis=1)
    logger.info('GC content calculated')

    # copy annotated_data and drop na values 
    annotated_data = annotated_data.copy()
    annotated_data = annotated_data.dropna()

    # convert to integer 
    exclude_cols = 'GCContent'
    for col in annotated_data.select_dtypes(exclude='object').columns:
        if col not in exclude_cols:
            annotated_data[col] = annotated_data[col].astype(int)

    # --------------------------- add QC metrics --------------------------- #
    # set random seed for reproducibility
    np.random.seed(42)

    # define the validation by number
    is_valid = annotated_data['Validation'] == 1
    is_invalid = annotated_data['Validation'] == 0

    # add in empty columns
    annotated_data['SupportingReads'] = 0
    annotated_data['SiteDepth'] = 0
    annotated_data['MatchingSequences'] = 0

    # ----------------------------- add QC metrics in normal gaussian distribution ----------------------------- #
    annotated_data.loc[is_valid, 'SupportingReads'] = np.clip(np.random.normal(250, 175, is_valid.sum()).astype(int), 0, None)
    annotated_data.loc[is_valid, 'SiteDepth'] = np.clip(np.random.normal(2750, 1650, is_valid.sum()).astype(int), 0, None)
    annotated_data.loc[is_valid, 'MatchingSequences'] = np.clip(np.random.normal(160, 100, is_valid.sum()).astype(int), 0, None)

    annotated_data.loc[is_invalid, 'SupportingReads'] = np.clip(np.random.normal(75, 70, is_invalid.sum()).astype(int), 0, None)
    annotated_data.loc[is_invalid, 'SiteDepth'] = np.clip(np.random.normal(1300, 1100, is_invalid.sum()).astype(int), 0, None)
    annotated_data.loc[is_invalid, 'MatchingSequences'] = np.clip(np.random.normal(55, 65, is_invalid.sum()).astype(int), 0, None)

    # ----------------------------- normalize QC metrics ----------------------------- #
    cols = ['SupportingReads', 'SiteDepth', 'MatchingSequences']

    for col in cols:
        max_val = annotated_data[col].max()
        annotated_data[col + 'Norm'] = annotated_data[col] / max_val if max_val > 0 else 0
    
    # drop non-normalized columns
    annotated_data = annotated_data.drop(columns=cols)

    # --------------------------- add in the QC weight --------------------------- #
    # get the 25% quantile value so 75% of the data is above this threshold
    reads_threshold = annotated_data['SupportingReadsNorm'].quantile(0.25)
    depth_threshold = annotated_data['SiteDepthNorm'].quantile(0.25)
    match_threshold = annotated_data['MatchingSequencesNorm'].quantile(0.25)

    # calculate the weight
    annotated_data['QCWeighted'] = annotated_data.apply(
        qc_weight,
        axis=1,
        reads_threshold=reads_threshold,
        depth_threshold=depth_threshold,
        match_threshold=match_threshold
    )

    logger.info(f'QC metrics added')

    # ======================================= save ======================================= #
    # save new file to csv 
    annotated_data.to_csv(annotated_data_path, index=False)

    logger.info(f'Saved CSV at: {annotated_data_path}')

    logger.info('--------------------------- done ---------------------------')
else:
    logger.info(f'annotated data saved at: {annotated_data_path} already exists.') 