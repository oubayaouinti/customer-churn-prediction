"""
Build report.pdf and scientific_poster.pdf from project artifacts using Microsoft Edge headless.
"""

import os
import subprocess
import markdown
from pathlib import Path
from pypdf import PdfReader

REPORT_DIR = Path(__file__).resolve().parent
EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def render_html_to_pdf(html_path: Path, pdf_path: Path):
    cmd = [
        EDGE_PATH,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--allow-file-access-from-files",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True)


def build_report_pdf():
    md_text = (REPORT_DIR / "report.md").read_text(encoding="utf-8")
    body_html = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "toc"],
    )

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Rapport - Prédiction du Désabonnement des Clients</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 18mm 18mm 18mm 18mm;
  }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10.5pt;
    line-height: 1.5;
    color: #1f2937;
  }}
  h1 {{
    font-size: 19pt;
    color: #0f3d6e;
    border-bottom: 2.5px solid #0f3d6e;
    padding-bottom: 6px;
    margin-top: 0;
  }}
  h2 {{
    font-size: 14pt;
    color: #0f3d6e;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 3px;
    margin-top: 20px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 11.5pt;
    color: #1e40af;
    margin-top: 14px;
    page-break-after: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 9.2pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 6px 8px;
    text-align: left;
  }}
  th {{
    background-color: #0f3d6e;
    color: #ffffff;
    font-weight: 600;
  }}
  tr:nth-child(even) td {{
    background-color: #f8fafc;
  }}
  blockquote {{
    border-left: 4px solid #d97706;
    background: #fffbeb;
    padding: 8px 12px;
    margin: 10px 0;
    color: #78350f;
    page-break-inside: avoid;
  }}
  code {{
    font-family: Consolas, monospace;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 9pt;
  }}
  pre {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 10px;
    overflow-x: auto;
    font-size: 8.8pt;
    page-break-inside: avoid;
  }}
  pre code {{
    background: transparent;
    padding: 0;
  }}
  img {{
    display: block;
    max-width: 92%;
    max-height: 360px;
    margin: 10px auto;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    page-break-inside: avoid;
  }}
  hr {{
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 14px 0;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    html_path = REPORT_DIR / "_temp_report.html"
    pdf_path = REPORT_DIR / "report.pdf"
    html_path.write_text(html, encoding="utf-8")
    render_html_to_pdf(html_path, pdf_path)
    html_path.unlink(missing_ok=True)
    return pdf_path


def build_poster_pdf():
    html = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Poster Scientifique - Prédiction du Désabonnement Client</title>
<style>
  @page {
    size: A3 landscape;
    margin: 8mm;
  }
  * {
    box-sizing: border-box;
  }
  body {
    font-family: "Segoe UI", Arial, sans-serif;
    margin: 0;
    padding: 0;
    color: #1e293b;
    background: #ffffff;
    font-size: 8.6pt;
    line-height: 1.32;
  }
  .header {
    background: linear-gradient(135deg, #0f3d6e 0%, #1d4ed8 100%);
    color: #ffffff;
    padding: 12px 18px;
    border-radius: 8px;
    margin-bottom: 10px;
  }
  .header h1 {
    margin: 0 0 4px 0;
    font-size: 16.5pt;
    letter-spacing: 0.2px;
  }
  .header .subtitle {
    font-size: 9.5pt;
    opacity: 0.92;
    display: flex;
    justify-content: space-between;
  }
  .grid {
    display: grid;
    grid-template-columns: 1fr 1.25fr 1fr;
    gap: 10px;
    align-items: start;
  }
  .col {
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .card {
    border: 1.2px solid #cbd5e1;
    border-radius: 6px;
    padding: 9px 11px;
    background: #f8fafc;
  }
  .card h2 {
    margin: -9px -11px 7px -11px;
    padding: 5px 11px;
    background: #0f3d6e;
    color: #ffffff;
    font-size: 10pt;
    border-radius: 5px 5px 0 0;
  }
  .card.highlight h2 {
    background: #b45309;
  }
  ul {
    margin: 4px 0;
    padding-left: 16px;
  }
  li {
    margin-bottom: 3px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0;
    font-size: 8pt;
  }
  th, td {
    border: 1px solid #cbd5e1;
    padding: 3.5px 5px;
    text-align: center;
  }
  th {
    background: #e2e8f0;
    color: #0f172a;
    font-weight: 700;
  }
  td:first-child, th:first-child {
    text-align: left;
  }
  tr.best td {
    background: #dbeafe;
    font-weight: 700;
  }
  .warn {
    background: #fffbeb;
    border-left: 3.5px solid #d97706;
    padding: 5px 8px;
    margin-top: 5px;
    font-size: 8pt;
    color: #78350f;
  }
  .fig-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    margin-top: 5px;
  }
  .fig-box {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 4px;
    text-align: center;
  }
  .fig-box img {
    width: 100%;
    height: auto;
    max-height: 175px;
    object-fit: contain;
  }
  .fig-single {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 4px;
    text-align: center;
    margin-top: 5px;
  }
  .fig-single img {
    width: 100%;
    max-height: 180px;
    object-fit: contain;
  }
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    margin: 5px 0;
  }
  .kpi {
    background: #ffffff;
    border: 1px solid #93c5fd;
    border-radius: 5px;
    padding: 5px;
    text-align: center;
  }
  .kpi .val {
    font-size: 12pt;
    font-weight: 700;
    color: #0f3d6e;
  }
  .kpi .lbl {
    font-size: 7.3pt;
    color: #475569;
  }
  .footer {
    margin-top: 8px;
    text-align: center;
    font-size: 7.8pt;
    color: #475569;
    border-top: 1px solid #cbd5e1;
    padding-top: 4px;
  }
</style>
</head>
<body>

<div class="header">
  <h1>Prédiction du Désabonnement des Clients dans le Secteur des Télécommunications à l'Aide des Techniques d'Apprentissage Automatique</h1>
  <div class="subtitle">
    <span><strong>Mini-Projet Machine Learning (Tâches 1–7)</strong> | Jeu de données : IBM Telco Customer Churn</span>
    <span>Décembre 2026 | Soumission : 18/12/2026</span>
  </div>
</div>

<div class="grid">
  <!-- COLUMN 1 -->
  <div class="col">
    <div class="card">
      <h2>1. Contexte &amp; Question de Recherche</h2>
      <p><strong>Problématique :</strong> Le désabonnement client (<em>churn</em>) engendre des pertes de revenus directes, alors que l'acquisition d'un nouveau client coûte nettement plus cher que sa rétention.</p>
      <p><strong>Question :</strong> <em>Les algorithmes d'apprentissage supervisé peuvent-ils prédire le départ d'un client télécom à partir de ses caractéristiques démographiques, contractuelles, de services et de facturation ?</em></p>
      <ul>
        <li><strong>Dataset :</strong> IBM Telco Customer Churn — <strong>7 043 clients</strong>, <strong>21 variables</strong>, <strong>0 doublon</strong>.</li>
        <li><strong>Déséquilibre cible :</strong> 1 869 <code>Churn=Yes</code> (<strong>26,53 %</strong>) vs 5 174 <code>No</code> (<strong>73,47 %</strong>).</li>
      </ul>
      <div class="warn">
        <strong>Portée géographique :</strong> Données fictives d'un opérateur californien. Les résultats ne sont pas automatiquement généralisables au marché tunisien sans réentraînement local.
      </div>
    </div>

    <div class="card">
      <h2>2. État de l'Art &amp; Préparation des Données</h2>
      <ul>
        <li><strong>Synthèse bibliographique :</strong> Barsotti et al. (2024) et études 2024–2026 montrent l'efficacité des ensembles (Random Forest, XGBoost) et la nécessité de métriques adaptées au déséquilibre (ROC-AUC, F1) sans comparer directement des scores issus de protocoles hétérogènes.</li>
        <li><strong>Nettoyage <code>TotalCharges</code> :</strong> 11 valeurs blanches identifiées (toutes avec <code>tenure=0</code> et <code>Churn=No</code>) → converties en numérique et imputées à <strong>0</strong>.</li>
        <li><strong>Encodage :</strong> Suppression <code>customerID</code>, cible binaire (0/1), one-hot encoding → <strong>30 variables</strong>.</li>
        <li><strong>Split stratifié 80/20 :</strong> 5 634 entraînement / 1 409 test hold-out (<code>random_state=42</code>).</li>
      </ul>
      <div class="fig-single">
        <img src="figures/churn_distribution.png" alt="Distribution Churn" style="max-height: 120px;">
      </div>
    </div>
  </div>

  <!-- COLUMN 2 -->
  <div class="col">
    <div class="card">
      <h2>3. Comparaison des Modèles (CV 5-Fold &amp; Jeu de Test Hold-Out)</h2>
      <div class="kpi-row">
        <div class="kpi"><div class="val">XGBoost</div><div class="lbl">Modèle Retenu</div></div>
        <div class="kpi"><div class="val">0,6180</div><div class="lbl">F1-Score Test</div></div>
        <div class="kpi"><div class="val">0,8339</div><div class="lbl">ROC-AUC Test</div></div>
        <div class="kpi"><div class="val">72,46 %</div><div class="lbl">Recall Churn</div></div>
      </div>
      <table>
        <thead>
          <tr>
            <th>Modèle</th>
            <th>CV ROC-AUC</th>
            <th>Accuracy</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1-Score</th>
            <th>Test AUC</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Logistic Regression</td>
            <td><strong>0,8460 ± 0,0125</strong></td>
            <td>0,7402</td>
            <td>0,5069</td>
            <td><strong>0,7861</strong></td>
            <td>0,6164</td>
            <td><strong>0,8414</strong></td>
          </tr>
          <tr>
            <td>Decision Tree</td>
            <td>0,7661 ± 0,0108</td>
            <td>0,7260</td>
            <td>0,4891</td>
            <td>0,7219</td>
            <td>0,5832</td>
            <td>0,7602</td>
          </tr>
          <tr>
            <td>Random Forest</td>
            <td>0,8335 ± 0,0114</td>
            <td>0,7615</td>
            <td><strong>0,5406</strong></td>
            <td>0,6765</td>
            <td>0,6010</td>
            <td>0,8302</td>
          </tr>
          <tr class="best">
            <td>XGBoost (Retenu)</td>
            <td>0,8306 ± 0,0087</td>
            <td><strong>0,7622</strong></td>
            <td>0,5388</td>
            <td>0,7246</td>
            <td><strong>0,6180</strong></td>
            <td>0,8339</td>
          </tr>
        </tbody>
      </table>
      <p style="margin:3px 0;"><strong>Protocole anti-fuite :</strong> Standardisation dans un <code>Pipeline</code> et pondération (<code>class_weight='balanced'</code>, <code>scale_pos_weight=2,77</code>) ajustées uniquement sur l'entraînement.</p>
      <div class="fig-row">
        <div class="fig-box">
          <img src="figures/roc_curves.png" alt="Courbes ROC">
        </div>
        <div class="fig-box">
          <img src="figures/confusion_matrices.png" alt="Matrices de Confusion">
        </div>
      </div>
    </div>

    <div class="card">
      <h2>4. Variables Déterminantes (XGBoost)</h2>
      <div class="fig-single">
        <img src="figures/feature_importance_xgb.png" alt="Feature Importance" style="max-height: 155px;">
      </div>
      <p style="margin:4px 0 0 0;">Les contrats long terme (<code>Contract_Two year</code>, <code>Contract_One year</code>) et le type de connexion (<code>InternetService_Fiber optic</code>) dominent la prédiction, complétés par le paiement électronique (<code>Electronic check</code>) et l'ancienneté (<code>tenure</code>).</p>
    </div>
  </div>

  <!-- COLUMN 3 -->
  <div class="col">
    <div class="card">
      <h2>5. Déploiement &amp; Interface Décisionnelle</h2>
      <ul>
        <li><strong>Application Web (<code>app/streamlit_app.py</code>) :</strong> Interface interactive permettant de saisir le profil complet d'un client (démographie, compte, services, facturation).</li>
        <li><strong>Sorties métier :</strong> Prédiction binaire (<code>Churn</code> / <code>No Churn</code>), probabilité estimée, jauge de risque (<code>LOW</code> &lt; 40 %, <code>MODERATE</code> 40–70 %, <code>HIGH</code> ≥ 70 %) et recommandations ciblées.</li>
        <li><strong>Architecture &amp; Cloud :</strong> Code modulaire (<code>src/</code>), reproductible (<code>notebooks/</code>, <code>requirements.txt</code>), versionné sous Git et prêt pour conteneurisation Docker / GCP Cloud Run.</li>
      </ul>
      <table>
        <thead>
          <tr><th>Profil Testé</th><th>Probabilité</th><th>Risque</th></tr>
        </thead>
        <tbody>
          <tr><td>Fibre, Mensuel, 1 mois, E-check</td><td><strong>95,71 %</strong></td><td>HIGH (Churn)</td></tr>
          <tr><td>DSL, Contrat 2 ans, 60 mois</td><td><strong>3,58 %</strong></td><td>LOW (No Churn)</td></tr>
        </tbody>
      </table>
    </div>

    <div class="card highlight">
      <h2>6. Conclusion, Limites &amp; Perspectives</h2>
      <ul>
        <li><strong>Bilan :</strong> Pipeline complet et reproductible validé ; XGBoost détecte <strong>72,46 %</strong> des churners (271/374) avec un F1-Score de <strong>0,6180</strong>. Logistic Regression reste une baseline solide (ROC-AUC = 0,8414).</li>
        <li><strong>Limites :</strong> Jeu californien fictif ; données statiques sans historique temporel ; seuil fixe à 0,50.</li>
        <li><strong>Perspectives :</strong> Explicabilité locale (SHAP), optimisation du seuil selon les coûts métier, déploiement GCP Cloud Run et réentraînement sur données d'opérateurs tunisiens.</li>
      </ul>
    </div>

    <div class="card">
      <h2>7. Références Clés</h2>
      <ul style="font-size: 7.7pt;">
        <li>Barsotti et al. (2024). <em>A Decade of Churn Prediction Techniques in the TelCo Domain: A Survey</em>.</li>
        <li><em>Explaining customer churn prediction in telecom industry using tabular ML models</em> (2024).</li>
        <li><em>ML–Based Customer Churn Prediction in Telecommunication Industry</em> (2026).</li>
        <li><em>End-to-end ML framework for customer churn prediction &amp; interactive decision support</em> (2026).</li>
        <li>IBM. <em>Telco Customer Churn Dataset</em> (GitHub IBM).</li>
      </ul>
    </div>
  </div>
</div>

<div class="footer">
  Mini-Projet Apprentissage Automatique | Prédiction du Désabonnement Client Télécom | Exécutions vérifiées sur Python / Scikit-learn / XGBoost / Streamlit
</div>

</body>
</html>
"""
    html_path = REPORT_DIR / "_temp_poster.html"
    pdf_path = REPORT_DIR / "scientific_poster.pdf"
    html_path.write_text(html, encoding="utf-8")
    render_html_to_pdf(html_path, pdf_path)
    html_path.unlink(missing_ok=True)
    return pdf_path


def main():
    report_pdf = build_report_pdf()
    poster_pdf = build_poster_pdf()

    for pdf in [report_pdf, poster_pdf]:
        reader = PdfReader(str(pdf))
        size_kb = pdf.stat().st_size / 1024
        first_line = (reader.pages[0].extract_text() or "").strip().splitlines()[0] if reader.pages else ""
        print(f"{pdf.name}: {len(reader.pages)} page(s), {size_kb:.1f} KB | First line: {first_line[:80]}")


if __name__ == "__main__":
    main()
