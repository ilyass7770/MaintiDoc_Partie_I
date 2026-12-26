"""Vecteurs lexicaux sans apprentissage, utiles pour les références exactes de pièces."""
from sklearn.feature_extraction.text import HashingVectorizer

encoder = HashingVectorizer(n_features=1024, ngram_range=(1, 2), strip_accents="unicode",
                            token_pattern=r"(?u)\b\w+\b", alternate_sign=True)


def vector(text):
    return encoder.transform([text]).toarray()[0].tolist()
