import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import unicodedata
import stopwordsiso

def get_stoplist():
    nltk.download("punkt")
    nltk.download("stopwords")
    nltk_languages = stopwords.fileids()
    nltk_stopwords = [word for lang in nltk_languages for word in stopwords.words(lang)]
    stopwordsiso_languages = stopwordsiso.langs()
    stopwordsiso_stopwords = list(stopwordsiso.stopwords(stopwordsiso_languages))
    sl = list(set(nltk_stopwords + stopwordsiso_stopwords))
    normalized_sl = list(set([unicodedata.normalize("NFKC", word.lower()) for word in sl]))

    return normalized_sl