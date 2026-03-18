# 📄 ResumeIQ — AI Resume Analyzer

An AI-powered resume analyzer that scores your resume against 
any job description using NLP and TF-IDF matching.

## 🔗 Live Demo
👉 [Try it live](https://huggingface.co/spaces/codewithishu/resumeiq)

## 🎯 Features
- **ATS Compatibility Score** — see how well your resume matches
- **Section Detection** — checks for all important resume sections
- **Keyword Analysis** — finds missing keywords from job description
- **Smart Suggestions** — tells you exactly how to improve
- **Visual Report** — beautiful charts showing your scores

## 🛠️ Tools & Libraries
- Python 3
- Gradio — web UI
- Scikit-learn — TF-IDF & cosine similarity
- PyPDF2 — PDF text extraction
- Matplotlib & Seaborn — visualizations
- Pandas & NumPy — data handling

## 🚀 How to Run Locally
```bash
git clone https://github.com/codewithishu/resume-analyzer
cd resume-analyzer
pip install gradio scikit-learn pandas numpy matplotlib seaborn PyPDF2
python app.py
```

## 💡 How It Works
1. Upload your resume as PDF
2. Paste any job description
3. Click Analyze
4. Get instant ATS score, keyword analysis and suggestions!