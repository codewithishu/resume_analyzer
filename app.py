
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import gradio as gr
import warnings
import os
warnings.filterwarnings("ignore")

def extract_text_from_pdf(pdf_file):
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text.strip()
    except:
        return ""

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def calculate_ats_score(resume_text, job_description):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    vectors = vectorizer.fit_transform([clean_text(resume_text), clean_text(job_description)])
    score = cosine_similarity(vectors[0], vectors[1])[0][0]
    return round(score * 100, 2)

def extract_keywords(text, top_n=20):
    vectorizer = TfidfVectorizer(stop_words="english", max_features=top_n, ngram_range=(1,2))
    vectorizer.fit_transform([clean_text(text)])
    return list(vectorizer.vocabulary_.keys())

def find_missing_keywords(resume_text, job_description):
    job_keywords = extract_keywords(job_description, top_n=30)
    resume_clean = clean_text(resume_text)
    missing = [kw for kw in job_keywords if kw not in resume_clean]
    present = [kw for kw in job_keywords if kw in resume_clean]
    return missing[:15], present[:15]

def detect_sections(resume_text):
    text_lower = resume_text.lower()
    sections = {
        "Contact Info":   any(x in text_lower for x in ["email", "phone", "linkedin", "github"]),
        "Education":      any(x in text_lower for x in ["education", "university", "college", "degree", "b.tech", "bsc"]),
        "Experience":     any(x in text_lower for x in ["experience", "internship", "worked", "employment"]),
        "Skills":         any(x in text_lower for x in ["skills", "technologies", "tools", "programming"]),
        "Projects":       any(x in text_lower for x in ["projects", "built", "developed", "created"]),
        "Certifications": any(x in text_lower for x in ["certification", "certified", "certificate", "course"]),
    }
    return sections

def score_resume_sections(resume_text):
    text_lower = resume_text.lower()
    scores = {}
    skill_keywords = ["python", "machine learning", "deep learning", "sql", "data",
                      "tensorflow", "pytorch", "pandas", "numpy", "scikit", "nlp",
                      "visualization", "tableau", "power bi", "excel", "java", "c++"]
    scores["Skills"] = min(100, sum(1 for s in skill_keywords if s in text_lower) * 10)
    exp_keywords = ["experience", "internship", "worked", "developed", "built",
                    "implemented", "designed", "managed", "led", "created"]
    scores["Experience"] = min(100, sum(1 for e in exp_keywords if e in text_lower) * 12)
    edu_keywords = ["university", "college", "degree", "b.tech", "bsc", "msc",
                    "gpa", "cgpa", "graduation", "bachelor", "master"]
    scores["Education"] = min(100, sum(1 for e in edu_keywords if e in text_lower) * 15)
    proj_keywords = ["project", "github", "deployed", "accuracy", "model",
                     "dataset", "analysis", "system", "application", "website"]
    scores["Projects"] = min(100, sum(1 for p in proj_keywords if p in text_lower) * 12)
    cert_keywords = ["certification", "certified", "certificate", "coursera",
                     "udemy", "nptel", "google", "aws", "microsoft"]
    scores["Certifications"] = min(100, sum(1 for c in cert_keywords if c in text_lower) * 20)
    return scores

def generate_suggestions(ats_score, sections, missing_keywords, section_scores):
    suggestions = []
    if ats_score < 40:
        suggestions.append("🔴 ATS score is low — add more keywords from the job description")
    elif ats_score < 70:
        suggestions.append("🟡 ATS score is moderate — try adding more relevant keywords")
    else:
        suggestions.append("🟢 Great ATS score! Your resume matches the job well")
    if not sections.get("Experience"):
        suggestions.append("🔴 No experience section found — add internships or projects as experience")
    if not sections.get("Skills"):
        suggestions.append("🔴 No skills section found — add a dedicated skills section")
    if not sections.get("Projects"):
        suggestions.append("🟡 Add more projects to strengthen your resume")
    if not sections.get("Certifications"):
        suggestions.append("🟡 Add certifications — try Coursera or Google certificates")
    if missing_keywords:
        suggestions.append(f"🔴 Add these missing keywords: {', '.join(missing_keywords[:5])}")
    if section_scores.get("Skills", 0) < 50:
        suggestions.append("🟡 Expand your skills section with more technologies")
    if section_scores.get("Projects", 0) < 50:
        suggestions.append("🟡 Add GitHub links and accuracy metrics to your projects")
    return suggestions

def generate_visual_report(ats_score, section_scores, present_keywords, missing_keywords):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor("#0a0a0f")
    ax1 = axes[0]
    ax1.set_facecolor("#0a0a0f")
    ax1.set_xlim(-1.5, 1.5)
    ax1.set_ylim(-1.5, 1.5)
    ax1.set_aspect("equal")
    ax1.axis("off")
    bg_circle = plt.Circle((0, 0), 1.2, color="#16161f", zorder=1)
    ax1.add_patch(bg_circle)
    color = "#4ade80" if ats_score >= 70 else "#facc15" if ats_score >= 40 else "#f87171"
    angle = (ats_score / 100) * 360
    theta = np.linspace(90, 90 - angle, 100)
    x = 0.9 * np.cos(np.radians(theta))
    y = 0.9 * np.sin(np.radians(theta))
    ax1.plot(x, y, color=color, linewidth=12, solid_capstyle="round", zorder=2)
    theta_bg = np.linspace(90, -270, 100)
    ax1.plot(0.9*np.cos(np.radians(theta_bg)), 0.9*np.sin(np.radians(theta_bg)),
             color="#2a2a3a", linewidth=12, zorder=1)
    ax1.text(0, 0.1, f"{ats_score}%", ha="center", va="center",
             fontsize=28, fontweight="bold", color=color)
    ax1.text(0, -0.3, "ATS Score", ha="center", va="center", fontsize=11, color="#888")
    label = "Excellent Match!" if ats_score >= 70 else "Moderate Match" if ats_score >= 40 else "Low Match"
    ax1.text(0, -0.6, label, ha="center", va="center", fontsize=10, color=color)
    ax1.set_title("ATS Compatibility", color="white", fontsize=13, fontweight="bold", pad=15)
    ax2 = axes[1]
    ax2.set_facecolor("#0a0a0f")
    sections_list = list(section_scores.keys())
    scores_list = list(section_scores.values())
    colors = ["#4ade80" if s >= 70 else "#facc15" if s >= 40 else "#f87171" for s in scores_list]
    bars = ax2.barh(sections_list, scores_list, color=colors, height=0.5)
    ax2.set_xlim(0, 110)
    ax2.set_facecolor("#0a0a0f")
    ax2.tick_params(colors="white")
    ax2.spines["bottom"].set_color("#2a2a3a")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#2a2a3a")
    for bar, score in zip(bars, scores_list):
        ax2.text(score + 2, bar.get_y() + bar.get_height()/2,
                 f"{score}%", va="center", color="white", fontsize=10)
    ax2.set_title("Section Scores", color="white", fontsize=13, fontweight="bold", pad=15)
    ax2.set_xlabel("Score (%)", color="#888")
    ax3 = axes[2]
    ax3.set_facecolor("#0a0a0f")
    present_count = len(present_keywords)
    missing_count = len(missing_keywords)
    if present_count + missing_count > 0:
        wedges, texts, autotexts = ax3.pie(
            [present_count, missing_count],
            explode=(0.05, 0.05),
            colors=["#4ade80", "#f87171"],
            autopct="%1.0f%%",
            startangle=90,
            textprops={"color": "white", "fontsize": 12}
        )
        for at in autotexts:
            at.set_fontsize(11)
            at.set_fontweight("bold")
    ax3.legend(
        handles=[
            mpatches.Patch(color="#4ade80", label=f"Present ({present_count})"),
            mpatches.Patch(color="#f87171", label=f"Missing ({missing_count})")
        ],
        loc="lower center", facecolor="#16161f",
        edgecolor="#2a2a3a", labelcolor="white", fontsize=10
    )
    ax3.set_title("Keyword Analysis", color="white", fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout(pad=3)
    plt.savefig("resume_report.png", dpi=150, bbox_inches="tight", facecolor="#0a0a0f")
    plt.close()
    return "resume_report.png"

def analyze_resume(pdf_file, job_description):
    if pdf_file is None:
        return "⚠️ Please upload a resume PDF!", "", "", "", None
    if not job_description.strip():
        return "⚠️ Please enter a job description!", "", "", "", None
    resume_text = extract_text_from_pdf(pdf_file)
    if not resume_text:
        return "⚠️ Could not extract text from PDF!", "", "", "", None
    ats_score = calculate_ats_score(resume_text, job_description)
    sections = detect_sections(resume_text)
    section_scores = score_resume_sections(resume_text)
    missing_kw, present_kw = find_missing_keywords(resume_text, job_description)
    suggestions = generate_suggestions(ats_score, sections, missing_kw, section_scores)
    if ats_score >= 70:
        score_display = f"🟢 ATS Score: {ats_score}% — Excellent Match!"
    elif ats_score >= 40:
        score_display = f"🟡 ATS Score: {ats_score}% — Moderate Match"
    else:
        score_display = f"🔴 ATS Score: {ats_score}% — Low Match"
    sections_display = "\n".join([
        f"{'✅' if found else '❌'} {section}"
        for section, found in sections.items()
    ])
    keywords_display = (
        f"✅ PRESENT KEYWORDS:\n{', '.join(present_kw)}\n\n"
        f"❌ MISSING KEYWORDS:\n{', '.join(missing_kw)}"
    )
    suggestions_display = "\n".join(suggestions)
    chart_path = generate_visual_report(ats_score, section_scores, present_kw, missing_kw)
    return score_display, sections_display, keywords_display, suggestions_display, chart_path

css = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&display=swap');
body, .gradio-container { font-family: 'Syne', sans-serif !important; background: #0a0a0f !important; }
.gradio-container { max-width: 900px !important; margin: 0 auto !important; }
h1 { font-family: 'Syne', sans-serif !important; font-size: 2.8rem !important; font-weight: 800 !important;
     background: linear-gradient(135deg, #ffffff 0%, #a0a8ff 50%, #ff6b9d 100%);
     -webkit-background-clip: text !important; -webkit-text-fill-color: transparent !important;
     background-clip: text !important; text-align: center !important; }
.stat-row { display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; margin-bottom: 1.5rem; }
.stat-chip { background: #16161f; border: 1px solid #2a2a3a; border-radius: 100px;
             padding: 5px 14px; font-size: 0.75rem; color: #aaa; font-family: 'DM Mono', monospace; }
.stat-chip span { color: #a0a8ff; font-weight: 600; }
textarea, input { background: #12121a !important; border: 1px solid #2a2a3a !important;
                  border-radius: 12px !important; color: #f0f0f0 !important;
                  font-family: 'DM Mono', monospace !important; }
button.primary { background: linear-gradient(135deg, #a0a8ff, #ff6b9d) !important;
                 border: none !important; border-radius: 12px !important;
                 font-family: 'Syne', sans-serif !important; font-weight: 700 !important;
                 color: #0a0a0f !important; font-size: 1rem !important; }
button.primary:hover { opacity: 0.85 !important; }
footer { display: none !important; }
"""

with gr.Blocks(css=css, title="ResumeIQ — AI Resume Analyzer") as demo:
    gr.HTML("""
        <h1>ResumeIQ</h1>
        <p style="text-align:center; color:#888; font-family:'DM Mono',monospace; font-size:0.9rem;">
        // AI-powered resume analyzer & ATS scorer</p>
        <div class="stat-row">
            <div class="stat-chip">powered by <span>TF-IDF + NLP</span></div>
            <div class="stat-chip">analyzes <span>ATS compatibility</span></div>
            <div class="stat-chip">detects <span>missing keywords</span></div>
            <div class="stat-chip">gives <span>smart suggestions</span></div>
        </div>
    """)
    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="📄 Upload Resume (PDF)", file_types=[".pdf"])
            jd_input = gr.Textbox(label="📋 Paste Job Description",
                                  placeholder="Paste the full job description here...", lines=10)
            analyze_btn = gr.Button("🔍 Analyze Resume", variant="primary")
        with gr.Column(scale=1):
            score_out = gr.Textbox(label="🎯 ATS Score", lines=2)
            sections_out = gr.Textbox(label="📑 Resume Sections Detected", lines=8)
    with gr.Row():
        keywords_out = gr.Textbox(label="🔑 Keyword Analysis", lines=8)
        suggestions_out = gr.Textbox(label="💡 Smart Suggestions", lines=8)
    with gr.Row():
        chart_out = gr.Image(label="📊 Visual Report", type="filepath")
    analyze_btn.click(
        fn=analyze_resume,
        inputs=[pdf_input, jd_input],
        outputs=[score_out, sections_out, keywords_out, suggestions_out, chart_out]
    )
    gr.HTML("""
        <div style="text-align:center; color:#333; font-size:0.78rem;
        font-family:'DM Mono',monospace; margin-top:2rem;
        padding-top:1rem; border-top:1px solid #1a1a2a;">
            built with Python · NLP · TF-IDF · Gradio · by
            <a href="https://github.com/codewithishu" style="color:#a0a8ff;">Menka</a>
        </div>
    """)

demo.launch()
