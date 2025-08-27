# ======================================= SET UP ======================================= #
# --------------------------- import libraries --------------------------- #
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import logging 
from pathlib import Path
import textwrap

# machine learning model 
from sklearn.ensemble import RandomForestClassifier

# processing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel

# metrics 
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
)

from imblearn.over_sampling import SMOTE

# --------------------------- create output folder for figures --------------------------- #
base_dir = Path.home() / 'Random_Forest_Model' 

figure_folder = base_dir / 'figures'
figure_folder.mkdir(parents=True, exist_ok=True)

log_dir = base_dir / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)

# --------------------------- set up log  --------------------------- #
logger = logging.getLogger()
logger.setLevel(logging.INFO)

log_path = log_dir / '2_random_forest_model_log.log'

if not logger.hasHandlers(): 
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter('%(levelname)s - %(asctime)s - %(message)s'))
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

# ======================================= DATA ======================================= #
# --------------------------- prepare initial data --------------------------- #
df = pd.read_csv(base_dir / 'annotated_integration_data.csv')

'''
'Chromosome','Location','Validation','Oncogene','OncogeneDistance', 'FragileSites', 'FragileSitesDistance', 'CpG','CpGDistance','PolyA','PolyADistance','GeneBounds','GeneBoundsDistance','Microsat','MicrosatDistance','Sequence','GCContent','SupportingReadsNorm','SiteDepthNorm','MatchingSequencesNorm','QCWeighted'
'''

# replace the chromosome column to just be integers 
df['Chromosome'] = df['Chromosome'].str.replace('chr', '').str.upper()

# log transform distance columns 
log_transform_columns = [
    'Location', 'OncogeneDistance', 'FragileSitesDistance', 'CpGDistance', 'PolyADistance', 'GeneBoundsDistance', 'MicrosatDistance'
]
df[log_transform_columns] = df[log_transform_columns].apply(lambda x: np.log1p(x))

# ======================================= MODEL ======================================= #
# ---------------------- set X and y values for model ---------------------- #
X = df.drop(columns=['Validation', 'Sequence'])
y = df['Validation']

# encode chromosome column using one hot
X = pd.get_dummies(X, columns=['Chromosome'])

# ---------------------- split into train+val and test ---------------------- #
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------- then split train+val into train and val ---------------------- #
# test size is 0.25 so it can be a 60/20/20 split
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, random_state=42, stratify=y_trainval
)

# ---------------------- normalize numerical features ---------------------- #
exclude_cols = ['Oncogene', 'FragileSites', 'CpG', 'PolyA', 'GeneBounds', 'Microsat', 'GCContent', 'SupportingReadsNorm', 'SiteDepthNorm', 'MatchingSequencesNorm', 'QCWeighted']
columns_to_scale = [col for col in X.columns if col not in exclude_cols and not col.startswith('Chromosome_')]

# ---------------------- scale columns ---------------------- #
scaler = StandardScaler()
X_train[columns_to_scale] = scaler.fit_transform(X_train[columns_to_scale])
X_val[columns_to_scale] = scaler.transform(X_val[columns_to_scale])
X_test[columns_to_scale] = scaler.transform(X_test[columns_to_scale])

# ---------------------- SMOTE (only on training set) ---------------------- #
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

# ---------------------- feature selection ---------------------- #
# select from model: removes less important features based on importance scores 
sfm = SelectFromModel(RandomForestClassifier(class_weight='balanced', n_estimators=200, max_samples=0.15, random_state=42), threshold='median')
sfm.fit(X_resampled, y_resampled)

# selected features returned as boolean values 
selected_features = X_resampled.columns[sfm.get_support()]

# transform dataset based on the selected features 
X_resampled_selected = pd.DataFrame(sfm.transform(X_resampled), columns=selected_features, index=X_resampled.index)
X_val_selected = pd.DataFrame(sfm.transform(X_val), columns=selected_features, index=X_val.index)
X_test_selected = pd.DataFrame(sfm.transform(X_test), columns=selected_features, index=X_test.index)

# ---------------------- train final model ---------------------- #
model = RandomForestClassifier(class_weight='balanced', n_estimators=200, max_samples=0.15, random_state=42)
model.fit(X_resampled_selected, y_resampled)

# ======================================= EVALUATE ======================================= #
# evaluate the train/test/validation sets 
def evaluate_model(model, X, y, name='Dataset', logger=None):
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    report = textwrap.dedent(f"""
        {name} Set:
        Accuracy: {accuracy_score(y, y_pred):.2f}
        AUC: {roc_auc_score(y, y_prob):.2f}
        {classification_report(y, y_pred)}
    """)

    if logger:
        logger.info(report)
    else:
        print(report)

# ---------------------- evaluate on training set ---------------------- #
evaluate_model(model, X_resampled_selected, y_resampled, split_name='Train', logger=logger)
evaluate_model(model, X_val_selected, y_val, split_name='Validation', logger=logger)
evaluate_model(model, X_test_selected, y_test, split_name='Test', logger=logger)

# get the y test values
y_test_pred = model.predict(X_test_selected)
y_test_prob = model.predict_proba(X_test_selected)[:, 1]

# ======================================= PLOT ======================================= #
# --------------------------- tree --------------------------- #
from sklearn.tree import plot_tree

# get feature names from X 
feature_names = X.columns.tolist()
class_names = y.unique().astype(str).tolist()

# get tree 
individual_tree = model.estimators_[0]

# plot
plt.figure(figsize=(24, 16))
plot_tree(
    individual_tree,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    max_depth=5,
    fontsize=10  
)

tree_path = figure_folder / 'decision_tree.png'
plt.savefig(tree_path)

# --------------------------- confusion matrix --------------------------- #
# confusion matrix for test data 
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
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

# --------------------------- feature importances --------------------------- #
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.title('Feature Importances (Selected Features Only)')
plt.bar(range(len(importances)), importances[indices], color='#d997de', align='center')
plt.xticks(range(len(importances)), [selected_features[i] for i in indices], rotation=90)
plt.tight_layout()

featureimportance_path = figure_folder / 'features.png'
plt.savefig(featureimportance_path)