"""
Recommender logic module.
Contains custom TF-IDF calculations, Cosine Similarity math,
and cold start onboarding and fallback systems.
"""

import math
import numpy as np
import pandas as pd
from src.utils import CATEGORY_SKILLS_MAP

class CustomTFIDFVectorizer:
    """
    A pure Python + NumPy implementation of TF-IDF Vectorizer
    specifically tailored for job roles and skill sets.
    """
    def __init__(self):
        self.vocabulary = []
        self.vocab_index = {}
        self.idf = []
        self.fitted = False

    def _tokenize(self, skill_string):
        """Splits comma-separated skills and strips whitespace."""
        if not isinstance(skill_string, str):
            return []
        return [skill.strip() for skill in skill_string.split(",") if skill.strip()]

    def fit(self, documents):
        """
        Fits the vectorizer on a collection of documents (list of comma-separated skill strings).
        Calculates the vocabulary and IDF for each term.
        """
        # Step 1: Build the vocabulary
        unique_skills = set()
        tokenized_docs = []
        for doc in documents:
            tokens = self._tokenize(doc)
            tokenized_docs.append(tokens)
            unique_skills.update(tokens)

        self.vocabulary = sorted(list(unique_skills))
        self.vocab_index = {skill: idx for idx, skill in enumerate(self.vocabulary)}
        
        # Step 2: Compute Inverse Document Frequency (IDF)
        # IDF = log(Total Documents / Documents with term t)
        n_docs = len(documents)
        self.idf = np.zeros(len(self.vocabulary))
        
        # Count document frequency for each skill
        for skill in self.vocabulary:
            df_t = sum(1 for tokens in tokenized_docs if skill in tokens)
            # Use slide 12 formula: log(Total Documents / Documents with term)
            # Since all vocabulary terms appear in at least one document, df_t >= 1 is guaranteed
            self.idf[self.vocab_index[skill]] = math.log(n_docs / df_t)

        self.fitted = True
        return self

    def transform_document(self, skill_string):
        """
        Transforms a single document's skill string into a TF-IDF vector.
        TF = (Count of term t in document d) / (Total terms in document d)
        """
        if not self.fitted:
            raise ValueError("Vectorizer must be fitted before transforming.")

        vector = np.zeros(len(self.vocabulary))
        tokens = self._tokenize(skill_string)
        if not tokens:
            return vector

        # Count frequencies
        token_counts = {}
        for token in tokens:
            if token in self.vocab_index:
                token_counts[token] = token_counts.get(token, 0) + 1

        total_terms = len(tokens)
        
        # Multiply TF * IDF
        for token, count in token_counts.items():
            idx = self.vocab_index[token]
            tf = count / total_terms
            vector[idx] = tf * self.idf[idx]

        return vector

    def transform_user(self, user_skills):
        """
        Transforms a user's skills dict {skill: rating} into a TF-IDF vector.
        Ratings are 1-5.
        TF_user = rating / sum(ratings)
        """
        if not self.fitted:
            raise ValueError("Vectorizer must be fitted before transforming.")

        vector = np.zeros(len(self.vocabulary))
        valid_user_skills = {s: r for s, r in user_skills.items() if s in self.vocab_index}
        if not valid_user_skills:
            return vector

        total_ratings = sum(valid_user_skills.values())
        
        # Compute TF * IDF for user
        for skill, rating in valid_user_skills.items():
            idx = self.vocab_index[skill]
            tf = rating / total_ratings
            vector[idx] = tf * self.idf[idx]

        return vector


def cosine_similarity(v1, v2):
    """
    Computes the cosine similarity between two vectors.
    cos(theta) = (A . B) / (||A|| * ||B||)
    """
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
        
    return float(dot_product / (norm_v1 * norm_v2))


class CareerRecommender:
    """
    Manages the recommendation pipeline:
    Ingestion -> Scoring -> Sorting -> Filtering
    And handles the Cold Start onboarding and fallbacks.
    """
    def __init__(self, dataset_df):
        self.df = dataset_df
        self.vectorizer = CustomTFIDFVectorizer()
        # Fit vectorizer on all job roles' skills
        self.vectorizer.fit(self.df["Skills"].tolist())
        
        # Pre-compute TF-IDF vectors for all job roles
        self.role_vectors = []
        for idx, row in self.df.iterrows():
            vec = self.vectorizer.transform_document(row["Skills"])
            self.role_vectors.append((row["Role"], vec))

    def recommend(self, user_skills=None, selected_categories=None):
        """
        Executes the 4-step recommendation pipeline:
        1. Ingestion (Resolves user skills / Cold Start)
        2. Scoring (Cosine Similarity)
        3. Sorting (Descending Score)
        4. Filtering (Top 3)
        """
        # STEP 1: Ingestion & Cold-Start checks
        is_user_cold = not user_skills

        # Handle Cold Start scenarios
        if is_user_cold:
            if selected_categories:
                # Flow A: Onboarding survey selected. Bootstrap skills from categories.
                bootstrapped_skills = {}
                for cat in selected_categories:
                    skills_for_cat = CATEGORY_SKILLS_MAP.get(cat, [])
                    for s in skills_for_cat:
                        # Give a baseline rating of 3 for bootstrapped skills
                        bootstrapped_skills[s] = 3.0
                user_skills = bootstrapped_skills
            else:
                # Flow B: Skipped survey completely. Return trending fallback list (sorted by DemandScore)
                trending = self.df.sort_values(by="DemandScore", ascending=False).head(3)
                recommendations = []
                for _, row in trending.iterrows():
                    recommendations.append({
                        "Role": row["Role"],
                        "Category": row["Category"],
                        "MatchScore": 0.0,  # Fallback matches have no custom similarity score
                        "Skills": row["Skills"],
                        "DemandScore": row["DemandScore"],
                        "MissingSkills": [],
                        "MatchingSkills": []
                    })
                return recommendations, True  # Returns list + IsFallback flag

        # Run similarity scoring
        user_vector = self.vectorizer.transform_user(user_skills)
        
        # STEP 2 & 3: Scoring & Sorting
        scores = []
        for role, role_vector in self.role_vectors:
            score = cosine_similarity(user_vector, role_vector)
            scores.append((role, score))
            
        # Sort by similarity score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        
        # STEP 4: Filtering (Top 3)
        top_scores = scores[:3]
        
        # Build detailed recommendation response
        recommendations = []
        for role, score in top_scores:
            row = self.df[self.df["Role"] == role].iloc[0]
            role_skills = [s.strip() for s in row["Skills"].split(",")]
            
            # Find matching and missing skills
            matching_skills = [s for s in role_skills if s in user_skills]
            missing_skills = [s for s in role_skills if s not in user_skills]
            
            recommendations.append({
                "Role": row["Role"],
                "Category": row["Category"],
                "MatchScore": round(score * 100, 1),  # Convert to percentage
                "Skills": row["Skills"],
                "DemandScore": row["DemandScore"],
                "MissingSkills": missing_skills,
                "MatchingSkills": matching_skills
            })
            
        return recommendations, False
