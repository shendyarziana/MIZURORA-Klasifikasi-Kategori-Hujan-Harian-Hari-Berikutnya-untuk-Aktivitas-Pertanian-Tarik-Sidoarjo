import warnings
import numpy as np
import pandas as pd
import requests
from scipy import stats
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.contingency_tables import mcnemar

warnings.filterwarnings("ignore")


class Tampilan:
    URUTAN = ["Tidak Hujan", "Hujan Ringan", "Hujan Sedang", "Hujan Lebat"]
    NAMA = {
        "T2M": "Suhu Rata-rata (T2M, °C)",
        "T2M_MAX": "Suhu Maksimum (T2M_MAX, °C)",
        "T2M_MIN": "Suhu Minimum (T2M_MIN, °C)",
        "RH2M": "Kelembapan Relatif (RH2M, %)",
        "WS2M": "Kecepatan Angin (WS2M, m/s)",
        "WD2M_sin": "Arah Angin - komponen sin",
        "WD2M_cos": "Arah Angin - komponen cos",
        "ALLSKY_SFC_SW_DWN": "Radiasi Surya (ALLSKY_SFC_SW_DWN)",
        "PS": "Tekanan Permukaan (PS, kPa)",
    }

    @staticmethod
    def nama(kolom):
        return Tampilan.NAMA.get(kolom, kolom)

    @staticmethod
    def format_p(p):
        return "< 0.0001" if p < 0.0001 else f"{p:.4f}"

    @staticmethod
    def distribusi(seri_dict):
        tabel = pd.DataFrame({k: v.value_counts() for k, v in seri_dict.items()})
        tabel = tabel.reindex(Tampilan.URUTAN).dropna(how="all").fillna(0).astype(int)
        for k in seri_dict:
            tabel[f"% {k}"] = (tabel[k] / tabel[k].sum() * 100).round(1)
        tabel.insert(0, "Kategori Hujan", tabel.index)
        return tabel.reset_index(drop=True)


class PengambilDataNasa:
    URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

    def __init__(self, lon=112.52, lat=-7.46, mulai="20200101", akhir="20251231"):
        self.lon = lon
        self.lat = lat
        self.mulai = mulai
        self.akhir = akhir
        self.parameter = "T2M,T2M_MAX,T2M_MIN,RH2M,WS2M,WD2M,ALLSKY_SFC_SW_DWN,PS,PRECTOTCORR"
        self.file_mentah = "nasa_power_tarik_2020_2025.csv"
        self.file_siap = "dataset_tarik_nasapower_t1_2020_2025.csv"

    def tarik(self):
        params = {
            "parameters": self.parameter,
            "community": "AG",
            "longitude": self.lon,
            "latitude": self.lat,
            "start": self.mulai,
            "end": self.akhir,
            "format": "JSON",
        }
        res = requests.get(self.URL, params=params, timeout=60)
        res.raise_for_status()
        df = pd.DataFrame(res.json()["properties"]["parameter"])
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        df.index.name = "tanggal"
        self.df = df.sort_index().reset_index().replace(-999.0, np.nan)
        self.df.to_csv(self.file_mentah, index=False)
        return self.df

    @staticmethod
    def kategori_hujan(mm):
        if pd.isna(mm):
            return np.nan
        elif mm < 0.5:
            return "Tidak Hujan"
        elif mm < 20:
            return "Hujan Ringan"
        elif mm <= 50:
            return "Hujan Sedang"
        return "Hujan Lebat"

    def bentuk_target(self):
        hujan_t1 = self.df["PRECTOTCORR"].shift(-1)
        self.df["target_hujan_t1"] = [self.kategori_hujan(mm) for mm in hujan_t1]
        self.df_siap = (
            self.df.dropna(subset=["target_hujan_t1"])
            .drop(columns=["PRECTOTCORR"])
            .reset_index(drop=True)
        )
        self.df_siap.to_csv(self.file_siap, index=False)
        return self.df_siap


class PraprosesTarik:
    def __init__(self, file_csv, target_col="target_hujan_t1"):
        self.file_csv = file_csv
        self.target_col = target_col
        self.fitur = [
            "T2M",
            "T2M_MAX",
            "T2M_MIN",
            "RH2M",
            "WS2M",
            "WD2M_sin",
            "WD2M_cos",
            "ALLSKY_SFC_SW_DWN",
            "PS",
        ]
        self.scaler = StandardScaler()
        self.batas = {}

    def siapkan_data(self, tahun_uji=2025):
        df = pd.read_csv(self.file_csv)
        df["tanggal"] = pd.to_datetime(df["tanggal"])
        df = df.sort_values("tanggal").reset_index(drop=True)
        rad = np.deg2rad(df["WD2M"])
        df["WD2M_sin"] = np.sin(rad)
        df["WD2M_cos"] = np.cos(rad)
        df[self.fitur] = df[self.fitur].interpolate(method="linear", limit_direction="both")
        df = df.dropna(subset=[self.target_col]).reset_index(drop=True)
        self.df = df
        self.train_df = df[df["tanggal"].dt.year < tahun_uji].copy().reset_index(drop=True)
        self.test_df = df[df["tanggal"].dt.year == tahun_uji].copy().reset_index(drop=True)
        for col in self.fitur:
            p1 = self.train_df[col].quantile(0.01)
            p99 = self.train_df[col].quantile(0.99)
            self.batas[col] = (p1, p99)
            self.train_df[col] = self.train_df[col].clip(p1, p99)
            self.test_df[col] = self.test_df[col].clip(p1, p99)
        self.X_train = pd.DataFrame(self.scaler.fit_transform(self.train_df[self.fitur]), columns=self.fitur)
        self.X_test = pd.DataFrame(self.scaler.transform(self.test_df[self.fitur]), columns=self.fitur)
        self.y_train = self.train_df[self.target_col].reset_index(drop=True)
        self.y_test = self.test_df[self.target_col].reset_index(drop=True)
        return self.X_train, self.y_train, self.X_test, self.y_test

    def transform_input(self, input_dict):
        row = input_dict.copy()
        rad = np.deg2rad(row["WD2M"])
        row["WD2M_sin"] = float(np.sin(rad))
        row["WD2M_cos"] = float(np.cos(rad))
        df_in = pd.DataFrame([{k: row[k] for k in self.fitur}])
        for col in self.fitur:
            p1, p99 = self.batas[col]
            df_in[col] = df_in[col].clip(p1, p99)
        return pd.DataFrame(self.scaler.transform(df_in), columns=self.fitur)

    def cek_vif(self):
        vif_tabel = pd.DataFrame({
            "variabel": self.fitur,
            "VIF": [variance_inflation_factor(self.X_train.values, i) for i in range(len(self.fitur))],
        })
        tampil = vif_tabel.sort_values("VIF", ascending=False).copy()
        tampil["Tingkat Kemiripan"] = pd.cut(
            tampil["VIF"], [-np.inf, 5, 10, np.inf], labels=["Rendah", "Sedang", "Tinggi"]
        ).astype(str)
        tampil["Variabel"] = tampil["variabel"].map(Tampilan.nama)
        tampil["VIF"] = tampil["VIF"].round(2)
        return tampil[["Variabel", "VIF", "Tingkat Kemiripan"]].reset_index(drop=True)


class AnovaTarik:
    def __init__(self, X, y):
        self.X = X.reset_index(drop=True)
        self.y = y.reset_index(drop=True)

    def jalankan_anova(self, alpha=0.05):
        kelompok = self.y.unique()
        baris = []
        for col in self.X.columns:
            data_grup = [self.X.loc[self.y == k, col].values for k in kelompok]
            f_val, p_val = stats.f_oneway(*data_grup)
            baris.append({"Variabel": Tampilan.nama(col), "f": float(f_val), "p": p_val})
        tabel = pd.DataFrame(baris).sort_values("f", ascending=False)
        tabel["Keputusan"] = np.where(tabel["p"] < alpha, "Signifikan", "Tidak signifikan")
        tabel["Nilai F"] = tabel["f"].round(2)
        tabel["Nilai p"] = tabel["p"].map(Tampilan.format_p)
        return tabel[["Variabel", "Nilai F", "Nilai p", "Keputusan"]].reset_index(drop=True)


class ModelKlasifikasiDasar:
    def __init__(self, nama_model, estimator, nama_fitur):
        self.nama_model = nama_model
        self.estimator = estimator
        self.nama_fitur = nama_fitur
        self.kelas = None

    def latih(self, X_train, y_train):
        self.estimator.fit(X_train, y_train)
        self.kelas = sorted(y_train.unique())
        return self

    def evaluasi(self, X_test, y_test):
        y_pred = self.estimator.predict(X_test)
        y_prob = self.estimator.predict_proba(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", labels=Tampilan.URUTAN, zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", labels=Tampilan.URUTAN, zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", labels=Tampilan.URUTAN, zero_division=0)
        kelas_model = list(self.estimator.classes_)
        y_bin = label_binarize(y_test, classes=kelas_model)
        try:
            if len(kelas_model) > 2:
                auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
            else:
                auc = roc_auc_score(y_test, y_prob[:, 1])
        except ValueError:
            auc = np.nan

        cm = pd.DataFrame(
            confusion_matrix(y_test, y_pred, labels=Tampilan.URUTAN),
            index=[f"Aktual: {k}" for k in Tampilan.URUTAN],
            columns=[f"Prediksi: {k}" for k in Tampilan.URUTAN],
        )
        laporan = classification_report(
            y_test, y_pred, labels=Tampilan.URUTAN, target_names=Tampilan.URUTAN, output_dict=True, zero_division=0
        )
        per_kelas = pd.DataFrame([
            {
                "Kategori": k,
                "Precision": round(laporan[k]["precision"], 4),
                "Recall": round(laporan[k]["recall"], 4),
                "F1-Score": round(laporan[k]["f1-score"], 4),
                "Jumlah Data": int(laporan[k]["support"]),
            }
            for k in Tampilan.URUTAN
        ])
        return {
            "Model": self.nama_model,
            "Akurasi": round(acc, 4),
            "Presisi_Macro": round(prec, 4),
            "Recall_Macro": round(rec, 4),
            "F1_Macro": round(f1, 4),
            "ROC_AUC": round(auc, 4) if pd.notna(auc) else None,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "cm": cm,
            "per_kelas": per_kelas,
        }


class PenafsirModel:
    @staticmethod
    def odds_ratio(estimator, fitur):
        hasil = {}
        for idx, k in enumerate(estimator.classes_):
            hasil[k] = pd.DataFrame({
                "Variabel": [Tampilan.nama(f) for f in fitur],
                "Koefisien (beta)": np.round(estimator.coef_[idx], 4),
                "Odds Ratio": np.round(np.exp(estimator.coef_[idx]), 4),
                "Pengaruh": np.where(estimator.coef_[idx] > 0, "Menaikkan peluang", "Menurunkan peluang"),
            })
        return hasil

    @staticmethod
    def kepentingan_rf(estimator, fitur):
        df_imp = pd.DataFrame({
            "Variabel": [Tampilan.nama(f) for f in fitur],
            "Tingkat Kepentingan": np.round(estimator.feature_importances_, 4),
        }).sort_values("Tingkat Kepentingan", ascending=False)
        df_imp.insert(0, "Peringkat", range(1, len(df_imp) + 1))
        return df_imp.reset_index(drop=True)


class PerbandinganModel:
    def __init__(self, kumpulan_hasil, y_test):
        self.kumpulan_hasil = kumpulan_hasil
        self.y_test = y_test

    def tabel_ringkas(self):
        tabel = pd.DataFrame([
            {
                "Model": h["Model"],
                "Akurasi": h["Akurasi"],
                "Presisi_Macro": h["Presisi_Macro"],
                "Recall_Macro": h["Recall_Macro"],
                "F1_Macro": h["F1_Macro"],
                "ROC_AUC": h["ROC_AUC"],
            }
            for h in self.kumpulan_hasil
        ]).sort_values("F1_Macro", ascending=False).reset_index(drop=True)
        return tabel

    def uji_mcnemar(self, alpha=0.05):
        benar = {h["Model"]: (h["y_pred"] == self.y_test.values) for h in self.kumpulan_hasil}
        nama_list = [h["Model"] for h in self.kumpulan_hasil]
        baris = []
        for i in range(len(nama_list)):
            for j in range(i + 1, len(nama_list)):
                m1, m2 = nama_list[i], nama_list[j]
                b = int(np.sum(benar[m1] & (~benar[m2])))
                c = int(np.sum((~benar[m1]) & benar[m2]))
                res = mcnemar([[0, b], [c, 0]], exact=True)
                baris.append({
                    "Model A": m1,
                    "Model B": m2,
                    "Benar hanya A": b,
                    "Benar hanya B": c,
                    "Nilai p": Tampilan.format_p(res.pvalue),
                    "Kesimpulan": "Signifikan" if res.pvalue < alpha else "Tidak signifikan",
                })
        return pd.DataFrame(baris)


def jalankan_semua_model(file_csv="dataset_tarik_nasapower_t1_2020_2025.csv"):
    pre = PraprosesTarik(file_csv)
    X_train, y_train, X_test, y_test = pre.siapkan_data(tahun_uji=2025)
    vif_hasil = pre.cek_vif()

    anova_uji = AnovaTarik(X_train, y_train)
    tabel_anova = anova_uji.jalankan_anova(alpha=0.05)

    model_lda = ModelKlasifikasiDasar("LDA", LinearDiscriminantAnalysis(), pre.fitur).latih(X_train, y_train)
    hasil_lda = model_lda.evaluasi(X_test, y_test)

    logreg_est = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model_logreg = ModelKlasifikasiDasar("Regresi Logistik Multinomial", logreg_est, pre.fitur).latih(X_train, y_train)
    hasil_logreg = model_logreg.evaluasi(X_test, y_test)
    odds_logreg = PenafsirModel.odds_ratio(logreg_est, pre.fitur)

    model_nb = ModelKlasifikasiDasar("Gaussian Naive Bayes", GaussianNB(), pre.fitur).latih(X_train, y_train)
    hasil_nb = model_nb.evaluasi(X_test, y_test)

    rf_est = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    model_rf = ModelKlasifikasiDasar("Random Forest", rf_est, pre.fitur).latih(X_train, y_train)
    hasil_rf = model_rf.evaluasi(X_test, y_test)
    imp_rf = PenafsirModel.kepentingan_rf(rf_est, pre.fitur)

    banding = PerbandinganModel([hasil_lda, hasil_logreg, hasil_nb, hasil_rf], y_test)
    tabel_ringkas = banding.tabel_ringkas()
    tabel_mcnemar = banding.uji_mcnemar()

    return {
        "pre": pre,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "vif_hasil": vif_hasil,
        "tabel_anova": tabel_anova,
        "models": {
            "Gaussian Naive Bayes": model_nb,
            "Regresi Logistik Multinomial": model_logreg,
            "LDA": model_lda,
            "Random Forest": model_rf,
        },
        "hasil": {
            "LDA": hasil_lda,
            "Regresi Logistik Multinomial": hasil_logreg,
            "Gaussian Naive Bayes": hasil_nb,
            "Random Forest": hasil_rf,
        },
        "odds_logreg": odds_logreg,
        "imp_rf": imp_rf,
        "tabel_ringkas": tabel_ringkas,
        "tabel_mcnemar": tabel_mcnemar,
    }
