# ======================================= SET UP ======================================= #
# --------------------------- import libraries --------------------------- #
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging 
from pathlib import Path
import textwrap

# sklearn + imblearn
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
)

# pipeline 
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

# save model 
import joblib

# --------------------------- create output folder for figures --------------------------- #
base_dir = Path.home() / 'Random_Forest_Model' 

figure_folder = base_dir / 'figures'
figure_folder.mkdir(parents=True, exist_ok=True)

log_dir = base_dir / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)

# --------------------------- set up log  --------------------------- #
logger = logging.getLogger()
logger.setLevel(logging.INFO)

log_path = log_dir / '3_model_log.log'

if not logger.hasHandlers(): 
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter('%(levelname)s - %(asctime)s - %(message)s'))
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

# ======================================= DATA ======================================= #
# --------------------------- load data --------------------------- #
df = pd.read_csv(base_dir / 'annotated_integration_data.csv')
# replace the chromosome column to just be integers 
df['Chromosome'] = df['Chromosome'].str.replace('chr', '').str.upper()

X = df.drop(columns=['Validation', 'Sequence'])
y = df['Validation']

# --------------------------- preprocess data --------------------------- #
# log transform distance columns 
log_transform_columns = [
    'Location', 'OncogeneDistance', 'FragileSitesDistance', 'CpGDistance', 'PolyADistance', 'GeneBoundsDistance', 'MicrosatDistance'
]
log_transformer = FunctionTransformer(np.log1p, validate=False)

# one-hot encoding 
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

# numerical features 
exclude_cols = ['Oncogene', 'FragileSites', 'CpG', 'PolyA', 'GeneBounds', 'Microsat', 'GCContent', 'SupportingReadsNorm', 'SiteDepthNorm', 'MatchingSequencesNorm', 'QCWeighted']
numeric_cols = [col for col in X.columns if col not in exclude_cols and col != 'Chromosome']

# pipeline preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('log', log_transformer, log_transform_columns),
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Chromosome']),
        ('pass', 'passthrough', exclude_cols),
    ]
)

# ======================================= PIPELINE ======================================= #
# --------------------------- set up pipeline --------------------------- #
pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('feature_selection', SelectFromModel(
        RandomForestClassifier(class_weight="balanced", n_estimators=200, max_samples=0.15, random_state=42),
        threshold='median'
    )),
    ('classifier', RandomForestClassifier(
        class_weight='balanced', n_estimators=200, max_samples=0.15, random_state=42
    ))
])

# ---------------------- split into train+val and test ---------------------- #
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------- then split train+val into train and val ---------------------- #
# test size is 0.25 so it can be a 60/20/20 split
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, random_state=42, stratify=y_trainval
)

# --------------------------- fit model --------------------------- #
pipeline.fit(X_train, y_train)

# ======================================= EVALUATION ======================================= #
# do the same evaluation as in the development script but on the pipeline instead 
def evaluate_set(name, X, y):
    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]
    acc = accuracy_score(y, y_pred)
    auc_score = roc_auc_score(y, y_prob)
    report = classification_report(y, y_pred)
    logger.info(textwrap.dedent(f'''
        {name} Set:
        Accuracy: {acc:.2f}
        AUC: {auc_score:.2f}
        {report}
    '''))
    return y_pred, y_prob

y_train_pred, y_train_prob = evaluate_set('Train', X_train, y_train)
y_val_pred, y_val_prob = evaluate_set('Validation', X_val, y_val)
y_test_pred, y_test_prob = evaluate_set('Test', X_test, y_test)

# ======================================= PLOT ======================================= #
# --------------------------- confusion matrix --------------------------- #
# confusion matrix for test data 
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pipeline.classes_)
disp.plot(cmap='PuRd')
plt.title('Confusion Matrix')

confusionmatrix_path = figure_folder / 'confusion_matrix.png'
plt.savefig(confusionmatrix_path)

# --------------------------- ROC and AUC --------------------------- #
# ROC and AUC for test data 
fpr, tpr, thresholds = roc_curve(y_test, y_test_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color='#d1426b', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='#81173b', lw=2, linestyle='--') 
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)

ROCAUC_path = figure_folder / 'ROC_curve.png'
plt.savefig(ROCAUC_path)

# ======================================= SAVE ======================================= #
model_path = base_dir / 'pipeline.pkl'
joblib.dump(pipeline, model_path)

logger.info(f'Pipeline saved to {model_path}')
