import os
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 📁 Création des dossiers pour stocker modèles et encoders
os.makedirs("models", exist_ok=True)
os.makedirs("encoders", exist_ok=True)

# 2. 📥 Chargement du dataset
file_path = "KDDTrain+.txt"
df = pd.read_csv(file_path, header=None)

# 3. 🏷️ Noms des colonnes
col_names = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes','land',
    'wrong_fragment','urgent','hot','num_failed_logins','logged_in','num_compromised',
    'root_shell','su_attempted','num_root','num_file_creations','num_shells',
    'num_access_files','num_outbound_cmds','is_host_login','is_guest_login',
    'count','srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
    'same_srv_rate','diff_srv_rate','srv_diff_host_rate','dst_host_count','dst_host_srv_count',
    'dst_host_same_srv_rate','dst_host_diff_srv_rate','dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate','dst_host_serror_rate','dst_host_srv_serror_rate',
    'dst_host_rerror_rate','dst_host_srv_rerror_rate', 'label', 'difficulty'
]
df.columns = col_names

# 4. 🔄 Encodage des colonnes catégorielles et sauvegarde
encoders = {}
for col in ['protocol_type', 'service', 'flag']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
    joblib.dump(le, f'encoders/encoder_{col}.pkl')

# 5. 🎯 Binarisation du label
df['label'] = df['label'].apply(lambda x: 0 if x == 'normal' else 1)

# 6. 🧪 Séparation X / y
X = df.drop(['label', 'difficulty'], axis=1)
y = df['label']

# 7. 🧼 Normalisation et sauvegarde
scaler = StandardScaler()
X = scaler.fit_transform(X)
joblib.dump(scaler, 'encoders/scaler.pkl')
#8. Split unique pour tous les modèles
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 8. 🧠 Random Forest
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
joblib.dump(rf_model, 'models/random_forest.pkl')

# Évaluation
print("\n🔍 [Random Forest] Rapport de classification :")
print(classification_report(y_test, rf_model.predict(X_test)))
sns.heatmap(confusion_matrix(y_test, rf_model.predict(X_test)), annot=True, cmap='Blues')
plt.title("Matrice de confusion - Random Forest")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.show()

# 9. 🔧 KNN
from sklearn.neighbors import KNeighborsClassifier
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)
joblib.dump(knn_model, 'models/knn.pkl')

print("\n🔍 [KNN] Rapport de classification :")
print(classification_report(y_test, knn_model.predict(X_test)))

# 10. 🔧 SVM
from sklearn.svm import SVC
#X_svm, _, y_svm, _ = train_test_split(X, y, test_size=0.8, random_state=42)
svm_model = SVC(kernel='rbf', random_state=42)
svm_model.fit(X_train, y_train)
joblib.dump(svm_model, 'models/svm.pkl')

print("\n🔍 [SVM] Rapport de classification :")
print(classification_report(y_test, svm_model.predict(X_test)))

# 11. 🔧 MLP
from sklearn.neural_network import MLPClassifier
mlp_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, activation='relu', solver='adam', random_state=42)
mlp_model.fit(X_train, y_train)
joblib.dump(mlp_model, 'models/mlp.pkl')

print("\n🔍 [MLP] Rapport de classification :")
print(classification_report(y_test, mlp_model.predict(X_test)))
