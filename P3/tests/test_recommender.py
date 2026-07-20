"""
Unit tests for CustomTFIDFVectorizer, cosine similarity math,
and CareerRecommender pipeline.
"""

import pytest
import numpy as np
import pandas as pd
from src.recommender import CustomTFIDFVectorizer, cosine_similarity, CareerRecommender
from src.dataset import load_dataset

# A mock dataset for testing
MOCK_ROLE_DATA = [
    {
        "Role": "Data Scientist",
        "Category": "Data Science & AI",
        "DemandScore": 95,
        "Skills": "Python, SQL, Machine Learning"
    },
    {
        "Role": "DevOps Engineer",
        "Category": "Cloud & DevOps",
        "DemandScore": 90,
        "Skills": "AWS, Docker, Kubernetes, Linux"
    },
    {
        "Role": "Backend Developer",
        "Category": "Software Engineering",
        "DemandScore": 88,
        "Skills": "Python, SQL, Java"
    }
]

@pytest.fixture
def mock_dataset():
    return pd.DataFrame(MOCK_ROLE_DATA)

def test_tfidf_fitting():
    """Test that CustomTFIDFVectorizer fits correctly and builds correct vocab/IDF."""
    vectorizer = CustomTFIDFVectorizer()
    docs = [
        "Python, SQL",
        "Python, Machine Learning",
        "Java"
    ]
    vectorizer.fit(docs)
    
    assert vectorizer.fitted
    # Expected vocabulary: sorted list of unique skills
    expected_vocab = sorted(["Python", "SQL", "Machine Learning", "Java"])
    assert vectorizer.vocabulary == expected_vocab
    
    # Test IDF weights
    # "Python" appears in 2 of 3 docs. IDF = log(3/2) = ~0.405
    # "SQL" appears in 1 of 3 docs. IDF = log(3/1) = ~1.098
    python_idx = vectorizer.vocab_index["Python"]
    sql_idx = vectorizer.vocab_index["SQL"]
    
    assert np.isclose(vectorizer.idf[python_idx], np.log(3/2))
    assert np.isclose(vectorizer.idf[sql_idx], np.log(3/1))

def test_tfidf_transform():
    """Test document and user TF-IDF transformations."""
    vectorizer = CustomTFIDFVectorizer()
    docs = [
        "Python, SQL",
        "Python, Machine Learning"
    ]
    vectorizer.fit(docs)
    
    # Document transform: "Python, SQL" has 2 terms. TF of each is 0.5.
    vec = vectorizer.transform_document("Python, SQL")
    
    python_idx = vectorizer.vocab_index["Python"]
    sql_idx = vectorizer.vocab_index["SQL"]
    ml_idx = vectorizer.vocab_index["Machine Learning"]
    
    assert vec[python_idx] == 0.5 * vectorizer.idf[python_idx]
    assert vec[sql_idx] == 0.5 * vectorizer.idf[sql_idx]
    assert vec[ml_idx] == 0.0

    # User transform: "Python" rating 5, "SQL" rating 3. Total ratings = 8.
    # User TF for Python = 5/8, for SQL = 3/8.
    user_skills = {"Python": 5, "SQL": 3, "NotInVocab": 4}
    user_vec = vectorizer.transform_user(user_skills)
    
    assert user_vec[python_idx] == (5/8) * vectorizer.idf[python_idx]
    assert user_vec[sql_idx] == (3/8) * vectorizer.idf[sql_idx]
    # Check that out of vocabulary skill is ignored
    assert len(user_vec) == len(vectorizer.vocabulary)

def test_cosine_similarity():
    """Test Custom Cosine Similarity math and edge cases."""
    v1 = np.array([1.0, 0.0, 3.0])
    v2 = np.array([1.0, 0.0, 3.0])
    
    # Identical vectors should return 1.0
    assert np.isclose(cosine_similarity(v1, v2), 1.0)
    
    # Magnitude invariance: different scales but same direction should return 1.0
    v3 = v1 * 5.0
    assert np.isclose(cosine_similarity(v1, v3), 1.0)
    
    # Orthogonal vectors should return 0.0
    v4 = np.array([0.0, 5.0, 0.0])
    assert np.isclose(cosine_similarity(v1, v4), 0.0)
    
    # Division by zero safety: zero vectors
    zero_vec = np.zeros(3)
    assert cosine_similarity(v1, zero_vec) == 0.0

def test_recommender_pipeline(mock_dataset):
    """Test that the CareerRecommender runs standard, survey, and fallback recommendations."""
    recommender = CareerRecommender(mock_dataset)
    
    # 1. Standard Matching (At least 3 skills)
    user_skills = {"Python": 5, "SQL": 4, "Machine Learning": 3}
    recs, is_fallback = recommender.recommend(user_skills=user_skills)
    
    assert not is_fallback
    assert len(recs) == 3 # Returns all 3 mock roles
    # Verify recommendations contain expected keys
    assert "Role" in recs[0]
    assert "MatchScore" in recs[0]
    assert "MissingSkills" in recs[0]
    assert "MatchingSkills" in recs[0]
    
    # Python + SQL + ML matches Data Scientist best. Check descending order.
    assert recs[0]["Role"] == "Data Scientist"
    assert recs[1]["Role"] == "Backend Developer"
    assert recs[2]["Role"] == "DevOps Engineer"

    # 2. Cold Start Onboarding Survey
    # Bootstrapping for category 'Cloud & DevOps' should inject default skills
    recs_survey, is_fallback_survey = recommender.recommend(selected_categories=["Cloud & DevOps"])
    assert not is_fallback_survey
    # Should match DevOps Engineer highest due to bootstrapped skills matching DevOps Engineer requirements
    assert recs_survey[0]["Role"] == "DevOps Engineer"

    # 3. Cold Start Skipped Fallback
    recs_fallback, is_fallback_empty = recommender.recommend()
    assert is_fallback_empty
    assert len(recs_fallback) == 3
    # Verify fallback is sorted by DemandScore: Data Scientist (95) -> DevOps Engineer (90) -> Backend Developer (88)
    assert recs_fallback[0]["Role"] == "Data Scientist"
    assert recs_fallback[1]["Role"] == "DevOps Engineer"
    assert recs_fallback[2]["Role"] == "Backend Developer"
