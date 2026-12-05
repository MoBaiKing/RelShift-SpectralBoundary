"""Fold-local B0 feature extractor; serializable by module name."""
import math
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from .preprocessing import preprocess_rows
PUNCT=[',','.','?','!',':',';','"','dash']
FEATURE_NAMES=['words','chars','mean_word_chars','digit_fraction','uppercase_fraction']+PUNCT+['relative_position','log_document_sentences']

def statistics_features(rows):
    result=[]
    for doc,i,s,y,L in rows:
        words=s.split();n=max(len(s),1)
        result.append([len(words),len(s),sum(map(len,words))/max(len(words),1),sum(c.isdigit() for c in s)/n,sum(c.isupper() for c in s)/n]+[s.count(p) if p not in ['"','dash'] else (sum(s.count(c) for c in '\"\'“”‘’') if p=='"' else sum(s.count(c) for c in '-–—')) for p in PUNCT]+[i/max(L-1,1),math.log1p(L)])
    return np.asarray(result,dtype=np.float64)

class Features:
    def __init__(self, preprocessing='raw'):
        self.preprocessing = preprocessing
        self.word=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,sublinear_tf=True)
        self.char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=30000,sublinear_tf=True)
        self.scaler=StandardScaler()
    def fit_transform(self,rows):
        rows, self.preprocessing_audit_ = preprocess_rows(rows, getattr(self, 'preprocessing', 'raw'))
        text=[r[2] for r in rows]
        return sp.hstack([self.word.fit_transform(text),self.char.fit_transform(text),sp.csr_matrix(self.scaler.fit_transform(statistics_features(rows)))],format='csr')
    def transform(self,rows):
        rows, _ = preprocess_rows(rows, getattr(self, 'preprocessing', 'raw'))
        text=[r[2] for r in rows]
        return sp.hstack([self.word.transform(text),self.char.transform(text),sp.csr_matrix(self.scaler.transform(statistics_features(rows)))],format='csr')
