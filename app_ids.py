import matplotlib.pyplot as plt
import seaborn as sns
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import pandas as pd
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from PIL import Image, ImageTk
import time

# --- Créer la fenêtre principale ---
app = tk.Tk()
# Charger l'image de fond
bg_image = Image.open("photo.png")
bg_image = bg_image.resize((1500, 700))  # Ajuster à la taille de la fenêtre
bg_photo = ImageTk.PhotoImage(bg_image)
background_label = tk.Label(app, image=bg_photo)
background_label.place(x=0, y=0, relwidth=1, relheight=1)

app.title("Système de Détection d'Intrusions - IDS avec IA")
app.geometry("1200x700")
app.configure(bg="#e6f2ff")

# --- Titre ---
titre = tk.Label(app, text="Détection d'Intrusions Réseau (IDS) avec IA", font=("Helvetica", 20, "bold"), bg="#e6f2ff", fg="#003366")
titre.pack(pady=20)

# --- Zone d'affichage des résultats ---
frame_resultats = tk.Frame(app, bg="#ffffff", bd=2, relief="groove")
frame_resultats.pack(fill="both", expand=True, padx=20, pady=20)

tree = ttk.Treeview(frame_resultats, columns=("Ligne", "Verdict", "Type", "Catégorie", "Remède"), show="headings")
tree.heading("Ligne", text="Ligne")
tree.heading("Verdict", text="✅Verdict")
tree.heading("Type", text="🛡️Type d'Attaque")
tree.heading("Catégorie", text="🎯Catégorie")
tree.heading("Remède", text="💊Remède")
for col in ("Ligne", "Verdict", "Type", "Catégorie", "Remède"):
    tree.column(col, width=200)
tree.pack(fill="both", expand=True)
scrollbar = ttk.Scrollbar(frame_resultats, orient="vertical", command=tree.yview)
scrollbar.pack(side="right", fill="y")
tree.configure(yscrollcommand=scrollbar.set)
# --- Menu déroulant pour choisir le modèle ---
modele_var = tk.StringVar()
modele_dropdown = ttk.Combobox(app, textvariable=modele_var, state="readonly", font=("Helvetica", 14))
modele_dropdown["values"] = ["Random Forest", "SVM", "MLP", "KNN"]
modele_dropdown.current(0)
modele_dropdown.pack(pady=10)

# --- Label pour précision ---
lbl_accuracy = tk.Label(app, text="", font=("Helvetica", 14), bg="#e6f2ff", fg="green")
lbl_accuracy.pack(pady=7)
lbl_analyse = tk.Label(app, text="", font=("Helvetica", 14), bg="#e6f2ff", fg="red")
lbl_analyse.pack(pady=7)
lbl_stats = tk.Label(app, text="", font=("Helvetica", 14), bg="#e6f2ff", fg="#990000")
lbl_stats.pack(pady=7)

# --- Fonction pour charger et prédire ---
def charger_csv_et_predire():
    filepath = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if not filepath:
        return

    try:
        for item in tree.get_children():
            tree.delete(item)
            lbl_accuracy.config(text="") #efface la précision précédente
            lbl_stats.config(text="") #efface les anciennes statistiques
        lbl_analyse.config(text="🔄 Analyse en cours...")
        app.update()
        # --- Charger fichier test ---
        df_test = pd.read_csv(filepath)
        if "difficulty" in df_test.columns:
         df_test = df_test.drop("difficulty",axis=1)
        df_test = df_test.dropna()

        # --- S'il y a une colonne 'label', la sauvegarder avant de l'enlever ---
        if 'label' in df_test.columns:
            labels_test = df_test['label']  # On garde les vrais types d'attaques
            df_test = df_test.drop('label', axis=1)
        else:
            labels_test = ["unknown"] * len(df_test)  # Si pas de label, on met inconnu

        # --- Préparation fichier test ---
        cat_columns = ['protocol_type', 'service', 'flag']
        for col in cat_columns:
            encoder = joblib.load(f'encoders/encoder_{col}.pkl')
            df_test[col] = encoder.transform(df_test[col])


        # --- Charger et préparer NSL-KDD pour entraîner ---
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

        df_train = pd.read_csv("KDDTrain+.txt", header=None)
        df_train.columns = col_names

        for col in cat_columns:
            le = LabelEncoder()
            df_train[col] = le.fit_transform(df_train[col])

        df_train["attack_type"] = df_train["label"]
        df_train['label'] = df_train['attack_type'].apply(lambda x: 0 if x == 'normal' else 1)
        df_train = df_train.drop("difficulty", axis=1)

        X_train = df_train.drop(["label", "attack_type"], axis=1)
        y_train = df_train["label"]

        # --- Choix du modèle ---
        model_name = modele_var.get()
        model_path = {
        "Random Forest": "models/random_forest.pkl",
        "SVM": "models/svm.pkl",
        "MLP": "models/mlp.pkl",
        "KNN": "models/knn.pkl"
        }
        try:
            model = joblib.load(model_path[model_name])
        except FileNotFoundError:
            messagebox.showerror("Erreur", f"Le modèle {model_name} n’a pas été trouvé dans le dossier 'models'.")
            lbl_analyse.config(text="❌ Chargement du modèle échoué.")
            return

        remedies = {
            'neptune': ('DoS', "Limiter SYN Flood, firewall adapté"),
            'smurf': ('DoS', "Désactiver ICMP Broadcast"),
            'back': ('DoS', "Surveiller les ports ouverts"),
            'teardrop': ('DoS', "Corriger la fragmentation IP"),
            'portsweep': ('Probe', "Bloquer scans de ports"),
            'ipsweep': ('Probe', "Limiter requêtes ICMP"),
            'nmap': ('Probe', "Surveiller scans NMAP, scans réseau"),
            'satan': ('Probe', "Renforcer la sécurité"),
            'guess_passwd': ('R2L', "Sécuriser les mots de passe"),
            'ftp_write': ('R2L', "Limiter permissions FTP"),
            'rootkit': ('U2R', "Détecter rootkits"),
            'buffer_overflow': ('U2R', "Protéger contre débordements"),
            'land': ('DoS', "Filtrer les paquets avec IP source identique à la destination"),
            'pod': ('DoS', "Mettre à jour le système pour corriger les failles IP"),
            'phf': ('R2L', "Désactiver les scripts vulnérables CGI"),
            'warezclient': ('R2L', "Limiter les permissions FTP anonymes"),
            'spy': ('R2L', "Surveiller les enregistreurs de frappe et comportements suspects"),
            'loadmodule': ('U2R', "Limiter l'exécution des modules non autorisés"),
            'multihop': ('R2L', "Bloquer les tunnels non sécurisés"),
            'imap': ('R2L', "Mettre à jour le serveur IMAP et limiter les connexions anonymes"),
            'warezmaster': ('R2L', "Restreindre l’accès aux répertoires FTP en écriture"),
            'perl': ('U2R', "Filtrer les scripts Perl suspects et limiter les privilèges d'exécution"),
            'normal': ('Normal', "Aucune action requise"),
        }
        start = time.time()
        
        scaler = joblib.load('encoders/scaler.pkl')
        df_test_scaled = scaler.transform(df_test)
        predictions = model.predict(df_test_scaled)
        
        end = time.time()
        elapsed_time= (end - start) * 1000
        
        lbl_accuracy.config(text=f"Modèle utilisé : {model_name}")

        # Si le fichier contient les vrais labels, on affiche la matrice de confusion
        if any(label != "unknown" for label in labels_test):
            y_true = [0 if lbl == 'normal' else 1 for lbl in labels_test]
            y_pred = predictions

            cm = confusion_matrix(y_true, y_pred)
            plt.figure(figsize=(6,5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal", "Attaque"], yticklabels=["Normal", "Attaque"])
            plt.title("Matrice de Confusion")
            plt.xlabel("Prédiction")
            plt.ylabel("Vrai label")
            plt.tight_layout()
            plt.show(block=False)


        # --- Affichage dans tableau ---
        for item in tree.get_children():
            tree.delete(item)

        rapport = []
        for i, pred in enumerate(predictions):
            if pred == 0:
                verdict = "✅ Normal"
                attack = "-"
                category = "-"
                remedy = "Aucun"
            else:
                attack = labels_test.iloc[i] if labels_test.iloc[i] != "normal" else "Unknown"
                category, remedy = remedies.get(attack, ("Inconnu", "Analyser manuellement"))
                verdict = "🚨 Attaque"
            tree.insert("", "end", values=(i+1, verdict, attack, category, remedy))

            rapport.append({"Ligne": i+1, "Verdict": verdict, "Type": attack, "Categorie": category, "Remède": remedy})

        rapport_df = pd.DataFrame(rapport)
        generer_rapport_html(rapport_df)

        # --- Nouveau : Afficher statistiques après détection ----
        nb_total = len(predictions)
        nb_attack = sum(1 for pred in predictions if pred == 1)
        nb_normal = nb_total - nb_attack

        # --- Mettre à jour le label directement dans l'interface ---
        lbl_stats.config(text=f"📊 {nb_total} connexions analysées : {nb_normal} normales ✅, {nb_attack} attaques détectées 🚨")

        # --- Nouveau : Camembert (graphique circulaire) ---
        plt.figure(figsize=(5,5))
        labels = ['Normales', 'Attaques']
        sizes = [nb_normal, nb_attack]
        colors = ['#66b3ff', '#ff6666']
        explode = (0.05, 0.1)
        plt.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%', shadow=True, startangle=140)
        plt.axis('equal')
        plt.title('Répartition Connexions Normales vs Attaques')
        plt.show(block=False)

        lbl_analyse.config(text="✅ Analyse terminée !")
        if any(label != "unknown" for label in labels_test):
            y_true = [0 if lbl == 'normal' else 1 for lbl in labels_test]
            y_pred = predictions
            acc=accuracy_score(y_true, y_pred)
            lbl_accuracy.config(text=f"✅ Précision sur fichier testé:{acc*100:.2f}%\n Temps d'éxécution: {elapsed_time:.2f} ms")
        else:
            lbl_accuracy.config(text=f"Modèle utilisé:{model_name}\n Temps d'éxécution: {elapsed_time:.2f} ms")

    except Exception as e:
        lbl_analyse.config(text="❌ Analyse échouée.")
        messagebox.showerror("Erreur", f"Une erreur est survenue :\n{e}")

# --- Fonction ouvrir rapport ---
def ouvrir_rapport_html():
        try:
            os.startfile(os.path.abspath("rapport_detection.html"))
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible d'ouvrir le rapport HTML : {e}")

# --- Fonction comparer modèles ---
def comparer_modeles():
    try:
        filepath = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if not filepath:
            return

        lbl_accuracy.config(text="")
        lbl_stats.config(text="")
        lbl_analyse.config(text="🔄 Analyse en cours...")

        df_test = pd.read_csv(filepath)

        # Nettoyage
        if "difficulty" in df_test.columns:
            df_test = df_test.drop("difficulty", axis=1)
        if "label" in df_test.columns:
            df_test = df_test.drop("label", axis=1)
        df_test = df_test.dropna()

        # 🔄 Encodage des colonnes catégorielles
        cat_columns = ['protocol_type', 'service', 'flag']
        for col in cat_columns:
            encoder = joblib.load(f'encoders/encoder_{col}.pkl')
            df_test[col] = encoder.transform(df_test[col])  # ✅ Appliquer à chaque colonne

        # 🔬 Normalisation
        scaler = joblib.load('encoders/scaler.pkl')
        df_test_scaled = scaler.transform(df_test)

        # 🔢 Charger les modèles
        modeles = {
            "Random Forest": joblib.load("models/random_forest.pkl"),
            "SVM": joblib.load("models/svm.pkl"),
            "MLP": joblib.load("models/mlp.pkl"),
            "KNN": joblib.load("models/knn.pkl")
        }

        scores = {}

        for nom, modele in modeles.items():
            preds = modele.predict(df_test_scaled)
            attaques = sum(preds)
            normales = len(preds) - attaques
            scores[nom] = (attaques, normales)

        # 📊 Affichage des barres
        noms_modeles = list(scores.keys())
        nb_attaques = [v[0] for v in scores.values()]
        nb_normales = [v[1] for v in scores.values()]
        total = [a + n for a, n in zip(nb_attaques, nb_normales)]

        plt.figure(figsize=(10, 6))
        x = range(len(noms_modeles))

        plt.bar(x, nb_attaques, width=0.4, label="🚨 Attaques", color='red')
        plt.bar([i + 0.4 for i in x], nb_normales, width=0.4, label="✅ Normales", color='green')

        for i in range(len(noms_modeles)):
            pct_att = (nb_attaques[i] / total[i]) * 100
            pct_norm = (nb_normales[i] / total[i]) * 100
            plt.text(x[i], nb_attaques[i] + 1, f"{pct_att:.1f}%", ha='center', color='black', fontweight='bold')
            plt.text(x[i] + 0.4, nb_normales[i] + 1, f"{pct_norm:.1f}%", ha='center', color='black', fontweight='bold')

        plt.xticks([i + 0.2 for i in x], noms_modeles)
        plt.title("Comparaison des modèles IDS (en pourcentage)\n" +
          f"Nombre total de connexions analysées : {len(df_test)}")
        plt.legend()
        plt.tight_layout()
        plt.show()


    except Exception as e:
        messagebox.showerror("Erreur", f"Une erreur est survenue :\n{e}")


btn_frame = tk.Frame(app, bg="#e6f2ff")
btn_frame.pack(pady=20)

btn_charger = tk.Button(btn_frame, text="📂 Charger un fichier CSV", font=("Helvetica", 14), bg="#0066cc", fg="white", command=charger_csv_et_predire)
btn_charger.grid(row=0, column=0, padx=10)

btn_comparer = tk.Button(btn_frame, text="📊 Comparer les Modèles", font=("Helvetica", 14), bg="#009900", fg="white", command=comparer_modeles)
btn_comparer.grid(row=0, column=1, padx=10)

btn_html = tk.Button(btn_frame, text="📝 Ouvrir Rapport HTML", font=("Helvetica", 14), bg="#ff6600", fg="white", command=ouvrir_rapport_html)
btn_html.grid(row=0, column=2, padx=10)

#--- Générer le rapport de détection ---
def generer_rapport_html(dataframe):
    html = """
    <html>
    <head>
        <title>Rapport de Détection IDS</title>
        <style>
            body { font-family: Arial; background-color: #f0f8ff; padding: 20px; }
            h1 { color: #003366; }
            table { width: 100%; border-collapse: collapse; margin-top: 20px; }
            th, td { border: 1px solid #ccc; padding: 8px; text-align: center; }
            th { background-color: #003366; color: white; }
            .attaque { background-color: #ffcccc; }
            .normal { background-color: #ccffcc; }
        </style>
    </head>
    <body>
        <h1>Rapport de Détection d'Intrusions</h1>
        <table>
            <tr><th>Ligne</th><th>Verdict</th><th>Type</th><th>Catégorie</th><th>Remède</th></tr>
    """
    for _, row in dataframe.iterrows():
        classe = "attaque" if "Attaque" in row["Verdict"] else "normal"
        html += f"<tr class='{classe}'><td>{row['Ligne']}</td><td>{row['Verdict']}</td><td>{row['Type']}</td><td>{row['Categorie']}</td><td>{row['Remède']}</td></tr>"

    html += """
        </table>
    </body>
    </html>
    """

    with open("rapport_detection.html", "w", encoding="utf-8") as f:
        f.write(html)

# --- Lancer ---
app.mainloop()
