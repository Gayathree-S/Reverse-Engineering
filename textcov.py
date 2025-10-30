import os
import streamlit as st
import PyPDF2
import torch
from transformers import pipeline
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
import re
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from rouge_score import rouge_scorer
import logging
import requests

# Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler('research_paper_summarizer.log')
stream_handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)
stream_handler.setFormatter(formatter)
logger.addHandler(file_handler)
logger.addHandler(stream_handler)

# NLTK downloads cached
@st.cache_resource
def download_nltk_models():
    try:
        nltk.data.find('tokenizers/punkt_tab/english')
    except LookupError:
        nltk.download('punkt_tab')
    try:
        nltk.data.find('tokenizers/punkt/english')
    except LookupError:
        nltk.download('punkt')

download_nltk_models()


class ResearchPaperSummarizer:
    def __init__(self):
        self.device = 0 if torch.cuda.is_available() else -1
        self.summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", device=self.device)
        self.qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad", device=self.device)

    def clean_text(self, text):
        text = re.sub(r'\[\d+\]', '', text)
        text = re.sub(r'\n+', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def split_into_chunks(self, text, max_chunk_length=2048):
        sentences = sent_tokenize(text)
        chunks = []
        current_chunk = []
        current_length = 0
        for sentence in sentences:
            sentence_length = len(sentence)
            if current_length + sentence_length > max_chunk_length:
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        return chunks

    def summarize_section(self, text, max_length=200, min_length=60):
        if not text or len(text.strip()) < 50:
            return ""
        cleaned = self.clean_text(text)
        if len(cleaned) <= 1024:
            summary = self.summarizer(cleaned, max_length=max_length, min_length=min_length, do_sample=False)
            return summary[0]['summary_text'] if summary else ""
        chunks = self.split_into_chunks(cleaned, max_chunk_length=1024)
        summaries = []
        for chunk in chunks:
            try:
                summary = self.summarizer(chunk, max_length=max_length, min_length=min_length, do_sample=False)
                if summary and summary[0]['summary_text']:
                    summaries.append(summary[0]['summary_text'])
            except Exception as e:
                logger.warning(f"Summarization chunk error: {e}")
                continue
        return " ".join(summaries[:5])

    def extract_sections(self, text):
        sections = defaultdict(str)
        patterns = {
            'abstract': r'(?:abstract|summary).*?\n(.*?)(?=introduction|\n\n|$)',
            'introduction': r'(?:introduction|background).*?\n(.*?)(?=methodology|methods|materials and methods|\n\n|$)',
            'methodology': r'(?:methodology|methods|materials and methods|experimental setup).*?\n(.*?)(?=results|\n\n|$)',
            'results': r'(?:results|findings).*?\n(.*?)(?=discussion|\n\n|$)',
            'discussion': r'discussion.*?\n(.*?)(?=conclusion|\n\n|$)',
            'conclusion': r'(?:conclusion|conclusions).*?\n(.*?)(?=references|bibliography|\n\n|$)'
        }
        for section, pattern in patterns.items():
            match = re.search(pattern, text.lower(), re.S | re.I)
            if match:
                sections[section] = match.group(1).strip()
            else:
                sections[section] = ""
        return sections

    def extract_figures(self, text):
        captions = re.findall(r'Figure\s?\d+[:.\-\s]?.*?(?=\n|$)', text, re.I)
        return [cap.strip() for cap in captions]

    def visualize_word_count(self, sections):
        word_counts = {sec: len(text.split()) for sec, text in sections.items() if text}
        if not word_counts:
            st.info("No section text found for visualization.")
            return
        fig, ax = plt.subplots(figsize=(8,5))
        sns.barplot(x=list(word_counts.keys()), y=list(word_counts.values()), ax=ax)
        ax.set_title('Section Word Counts')
        ax.set_ylabel('Word Count')
        ax.set_xlabel('Section')
        plt.xticks(rotation=45)
        st.pyplot(fig)

    def visualize_sentence_lengths(self, full_text):
        sentences = sent_tokenize(full_text)
        if not sentences:
            st.info("No sentences found for visualization.")
            return
        lengths = [len(sent.split()) for sent in sentences]
        fig, ax = plt.subplots(figsize=(8,5))
        sns.histplot(lengths, bins=20, kde=True, ax=ax)
        ax.set_title('Sentence Length Distribution')
        ax.set_xlabel('Words per Sentence')
        ax.set_ylabel('Frequency')
        st.pyplot(fig)

    def calculate_rouge(self, generated_summary, reference):
        if not generated_summary or not reference:
            return {}
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        return scorer.score(reference, generated_summary)

    def answer_question(self, question, context):
        if not question or not context:
            return "Question or context missing."
        try:
            result = self.qa_pipeline(question=question, context=context)
            return result.get("answer", "No answer found.")
        except Exception as e:
            logger.error(f"QA pipeline error: {e}")
            return "Error answering question."

@st.cache_data
def extract_text_from_pdf(pdf_file):
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        if not pdf_reader.pages:
            st.error("PDF has no readable pages.")
            return None
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        if not text.strip():
            st.warning("No extractable text found in PDF.")
            return None
        return text
    except Exception as e:
        st.error(f"Failed to read PDF: {e}")
        return None

@st.cache_data
def get_word_meaning(word):
    try:
        resp = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}")
        if resp.status_code == 200:
            data = resp.json()
            meanings = []
            for item in data[0].get("meanings", []):
                pos = item.get("partOfSpeech", "")
                for d in item.get("definitions", []):
                    meanings.append(f"({pos}) {d.get('definition','')}")
            return "\n".join(meanings) if meanings else "No meaning found."
        else:
            return "No meaning found."
    except Exception as e:
        return f"Error fetching meaning: {e}"

def highlight_complex_words(text, complex_words):
    def repl(m):
        w = m.group(0)
        if w.lower() in complex_words:
            return f'<span style="color:#1a73e8; cursor:pointer; text-decoration:underline;">{w}</span>'
        return w
    pattern = re.compile(r'\b(' + '|'.join(map(re.escape, complex_words)) + r')\b', re.I)
    return pattern.sub(repl, text)

def main():
    st.set_page_config(page_title="Research Paper Summarizer", page_icon="📚")
    st.title("📚 Research Paper Summarizer")
    st.write("Upload a research paper PDF to get summaries, dictionary lookup, and Q&A.")

    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    if uploaded_file is None:
        return

    summarizer = ResearchPaperSummarizer()
    paper_text = extract_text_from_pdf(uploaded_file)
    if not paper_text:
        return

    title = uploaded_file.name
    sections = summarizer.extract_sections(paper_text)
    figures = summarizer.extract_figures(paper_text)

    complex_words = {w.lower() for w in word_tokenize(paper_text) if len(w) > 9 and w.isalpha()}

    st.header("Paper Title")
    st.write(title)

    st.subheader("Abstract Summary")
    if sections['abstract']:
        summary = summarizer.summarize_section(sections['abstract'])
        st.text_area("Abstract Summary (copyable)", summary, height=150)
    else:
        st.info("Abstract section not found.")

    st.subheader("Conclusion Summary")
    if sections['conclusion']:
        summary = summarizer.summarize_section(sections['conclusion'])
        st.text_area("Conclusion Summary (copyable)", summary, height=150)
    else:
        st.info("Conclusion section not found.")

    st.subheader("Figures Captions")
    if figures:
        for fig in figures:
            st.write(fig)
    else:
        st.info("No figure captions found.")

    st.subheader("Overall Summary with Highlighted Complex Words")
    combined = (sections['abstract'] or "") + " " + (sections['conclusion'] or "")
    highlighted_text = highlight_complex_words(combined, complex_words)
    st.markdown(highlighted_text, unsafe_allow_html=True)

    st.subheader("Dictionary Lookup")
    word_to_lookup = st.text_input("Enter a complex word:")
    if word_to_lookup:
        meaning = get_word_meaning(word_to_lookup.lower())
        st.text_area(f"Meaning of '{word_to_lookup}'", meaning, height=150)

    st.subheader("Visualizations")
    summarizer.visualize_word_count(sections)
    summarizer.visualize_sentence_lengths(paper_text)

    st.subheader("ROUGE Scores")
    rouge_scores = summarizer.calculate_rouge(
        summarizer.summarize_section(sections.get('abstract', '')),
        sections.get('abstract', '')
    )
    if rouge_scores:
        st.write(f"ROUGE-1: {rouge_scores.get('rouge1')}")
        st.write(f"ROUGE-2: {rouge_scores.get('rouge2')}")
        st.write(f"ROUGE-L: {rouge_scores.get('rougeL')}")

    st.subheader("Ask a Question about the Paper")
    user_question = st.text_input("Enter your question:")
    if user_question:
        answer = summarizer.answer_question(user_question, paper_text)
        st.markdown(f"**Answer:** {answer}")

if __name__ == "__main__":
    main()
