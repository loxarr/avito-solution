import re
from pathlib import Path
import numpy as np
import pandas as pd
import nltk
from bs4 import BeautifulSoup
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

nltk.download("punkt", quiet=True)

STOPWORDS = {
    "как",
    "что",
    "когда",
    "где",
    "почему",
    "можно",
    "могу",
    "мне",
    "если",
    "не",
    "ни",
    "да",
    "нет",
    "но",
    "и",
    "или",
    "а",
    "на",
    "за",
    "из",
    "по",
    "с",
    "к",
    "у",
    "в",
    "без",
    "до",
    "для",
    "при",
    "про",
    "через",
    "этот",
    "этом",
    "так",
    "такой",
    "тут",
    "там",
    "уже",
    "ещё",
    "еще",
    "только",
    "будет",
    "быть",
    "ли",
    "же",
}


def clean_html(text):
    """Удаляет HTML-разметку"""
    return BeautifulSoup(str(text), "html.parser").get_text(separator=" ", strip=True)


def preprocess_text(text):
    """Нормализует текст"""
    text = clean_html(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def canonicalize_token(token):
    """Нормализует близкие формы слов"""

    token = token.lower()
    if token.startswith(("отправ", "переда", "перед")):
        return "отправить"
    if token.startswith(("верн", "возврат", "отказ", "отмен")):
        return "вернуть"
    if token.startswith(("оплат", "платеж", "платёж", "сумм", "денег", "деньг")):
        return "оплата"
    if token.startswith(("товар", "заказ", "покупк", "покупа", "продаж")):
        return "товар"
    if token.startswith(("продавц", "покупател", "получател")):
        return "участник"
    if token.startswith(("забира", "забра", "получ")):
        return "получить"
    return token


def tokenize(text):
    """Токенизирует текст"""

    text = preprocess_text(text).lower()
    text = re.sub(r"[^а-яё0-9\s]", " ", text)
    tokens = []
    for token in word_tokenize(text, language="russian"):
        token = canonicalize_token(token)
        if len(token) <= 1 or token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def parse_ground_truth(value):
    return [int(x) for x in str(value).split() if str(x).strip()]


class RetrievalPipeline:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.articles = pd.read_feather(self.base_dir / "articles.f")
        self.calibration = pd.read_feather(self.base_dir / "calibration.f")
        self.test = pd.read_feather(self.base_dir / "test.f")

        self._prepare_text_fields()
        self._build_index()

    def _prepare_text_fields(self):
        self.articles["title_text"] = self.articles["title"].fillna("").apply(preprocess_text)
        self.articles["body_text"] = self.articles["body"].fillna("").apply(preprocess_text)
        self.articles["text"] = (self.articles["title_text"] + " " + self.articles["body_text"]).apply(preprocess_text)
        self.articles["text_processed"] = self.articles["text"].apply(preprocess_text)
        self.articles["title_processed"] = self.articles["title_text"].apply(preprocess_text)
        self.calibration["query_text_processed"] = self.calibration["query_text"].fillna("").apply(preprocess_text)

    def _build_index(self):
        self.article_ids = self.articles["article_id"].astype(int).tolist()

        self.article_title_tokens = [set(tokenize(text)) for text in self.articles["title_processed"].tolist()]
        self.article_body_tokens = [set(tokenize(text)) for text in self.articles["body_text"].tolist()]
        self.article_title_texts_lower = [text.lower() for text in self.articles["title_processed"].tolist()]
        self.article_body_texts_lower = [text.lower() for text in self.articles["body_text"].tolist()]

        self.bm25_body = BM25Okapi([tokenize(doc) for doc in self.articles["text_processed"]])
        self.bm25_title = BM25Okapi([tokenize(doc) for doc in self.articles["title_processed"]])

        self.embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.doc_embeddings = self.embedder.encode(
            self.articles["text_processed"].tolist(),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        self.calibration_embeddings = self.embedder.encode(
            self.calibration["query_text_processed"].tolist(),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.query_embedding_cache = {}

    def get_query_embedding(self, query_text):
        query_processed = preprocess_text(query_text)
        if query_processed not in self.query_embedding_cache:
            self.query_embedding_cache[query_processed] = self.embedder.encode(
                [query_processed],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
        return self.query_embedding_cache[query_processed]

    def retrieve(self, query_text, top_n=10, use_calibration_neighbors=True, exclude_index=None):
        query_processed = preprocess_text(query_text)
        query_tokens = tokenize(query_processed)
        query_terms = [token for token in set(query_tokens) if len(token) > 2]
        query_emb = self.get_query_embedding(query_processed)

        scores = {article_id: 0.0 for article_id in self.article_ids}

        if query_tokens:
            body_scores = self.bm25_body.get_scores(query_tokens)
            title_scores = self.bm25_title.get_scores(query_tokens)
            dense_scores = self.doc_embeddings @ query_emb

            for index, article_id in enumerate(self.article_ids):
                score = 0.0
                score += body_scores[index] * 0.8 + title_scores[index] * 1.8 + dense_scores[index] * 1.0

                overlap_title = len(set(query_terms) & self.article_title_tokens[index])
                overlap_body = len(set(query_terms) & self.article_body_tokens[index])
                score += overlap_title * 5.0 + overlap_body * 2.5

                title_lower = self.article_title_texts_lower[index]
                body_lower = self.article_body_texts_lower[index]

                if query_processed.lower() in title_lower:
                    score += 20.0
                if any(term in title_lower for term in query_terms):
                    score += 3.0
                if any(term in body_lower for term in query_terms):
                    score += 1.5

                scores[article_id] = score

        if use_calibration_neighbors:
            neighbor_indices = list(range(len(self.calibration)))
            if exclude_index is not None:
                neighbor_indices = [idx for idx in neighbor_indices if idx != exclude_index]

            if neighbor_indices:
                sims = self.calibration_embeddings[neighbor_indices] @ query_emb
                top_neighbor_positions = np.argsort(sims)[::-1][:12]
                for rank, local_pos in enumerate(top_neighbor_positions):
                    neighbor_idx = neighbor_indices[local_pos]
                    similarity = float(sims[local_pos])
                    gt_ids = parse_ground_truth(self.calibration.iloc[neighbor_idx]["ground_truth"])
                    for article_id in gt_ids:
                        scores[article_id] += similarity * 8.0
                    if rank < 6:
                        for article_id in gt_ids:
                            scores[article_id] += similarity * 2.0

        ranked_ids = [
            article_id for article_id, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        ]
        return ranked_ids[:top_n]

    def evaluate_calibration_leave_one_out(self):
        ap_sum = 0.0
        for idx, row in self.calibration.iterrows():
            gt = set(parse_ground_truth(row["ground_truth"]))
            preds = self.retrieve(row["query_text"], exclude_index=idx)
            rel = 0
            ap = 0.0
            for rank, pid in enumerate(preds[:10], 1):
                if pid in gt:
                    rel += 1
                    ap += rel / rank
            if gt:
                ap /= len(gt)
                ap_sum += ap
        return ap_sum / len(self.calibration)

    def generate_submission(self, output_path="answer.csv"):
        answers = [" ".join(map(str, self.retrieve(query_text))) for query_text in self.test["query_text"].fillna("").tolist()]
        self.test["answer"] = answers
        self.test[["query_id", "answer"]].to_csv(output_path, index=False)
        return output_path


def main():
    pipeline = RetrievalPipeline()
    output_path = pipeline.generate_submission()
    metric = pipeline.evaluate_calibration_leave_one_out()
    print(metric)


if __name__ == "__main__":
    main()
