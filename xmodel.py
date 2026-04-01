from newspaper import Article
import pandas as pd
# import numpy as np
import pickle
from newsapi import NewsApiClient
import nltk
nltk.download('punkt')

import numpy as np
if not hasattr(np, "bool"):
    np.bool = bool




# newsapi=NewsApiClient(api_key='7d125ba012bc447681da91239d255267')
newsapi=NewsApiClient(api_key='4ba53a60c13c4f28a678c2862e11ea25')

passiveaggressive_model=pickle.load(open("model.pickle","rb"))
tfidf_vectorizer=pickle.load(open("vectorizer.pickle","rb"))

# def predict_fake(title,text):
    
#     data={"Unnamed: 0":["0000"], "title":[title], "text":[text], "label":["FAKE/REAL"]}
#     frame=pd.DataFrame(data, columns= ["Unnamed: 0", "title","text","label"])
#     frame.drop("label",axis=1)
#     tfidf_test=tfidf_vectorizer.transform(frame['text'])
#     pred = passiveaggressive_model.predict(tfidf_test)
#     # 🔹 Map 0 → FAKE, 1 → REAL
#     if pred[0] == 0:
#         return "FAKE"
#     else:
#         return "REAL"
#     # return pred[0]



#   working predict fake 2

# def predict_fake(title, text):
#     combined = title + " " + text  # Combine for stronger context
#     tfidf_test = tfidf_vectorizer.transform([combined])
#     pred = passiveaggressive_model.predict(tfidf_test)

#     # Get prediction label
#     label = "FAKE" if pred[0] == 0 else "REAL"

#     # Extract feature importance (weights)
#     feature_names = tfidf_vectorizer.get_feature_names()
#     coefs = passiveaggressive_model.coef_[0]

#     # Get non-zero words from this article
#     indices = tfidf_test.nonzero()[1]
#     word_weights = [(feature_names[i], coefs[i]) for i in indices]

#     # Sort words by absolute weight (most influential first)
#     top_words = sorted(word_weights, key=lambda x: abs(x[1]), reverse=True)[:10]

#     return label, top_words


# def predict_fake(title, text):
#     data = {"Unnamed: 0":["0000"], "title":[title], "text":[text], "label":["FAKE/REAL"]}
#     frame = pd.DataFrame(data, columns=["Unnamed: 0", "title", "text", "label"])
#     frame.drop("label", axis=1)
#     tfidf_test = tfidf_vectorizer.transform(frame['text'])
#     pred = passiveaggressive_model.predict(tfidf_test)

#     feature_names = tfidf_vectorizer.get_feature_names()
#     important_indices = tfidf_test[0].nonzero()[1]
#     important_scores = tfidf_test[0].data
#     important_words = [(feature_names[i], round(score, 3)) for i, score in zip(important_indices, important_scores)]

#     label = "FAKE" if pred[0] == 0 else "REAL"
#     return label, sorted(important_words, key=lambda x: -abs(x[1]))[:10]   # top 10 by weight

import numpy as np

def predict_fake(title, text):
    combined = title + " " + text
    tfidf_test = tfidf_vectorizer.transform([combined])
    pred = passiveaggressive_model.predict(tfidf_test)
    decision = passiveaggressive_model.decision_function(tfidf_test)[0]
    confidence = 1 / (1 + np.exp(-abs(decision))) * 100   

    label = "FAKE" if pred[0] == 0 else "REAL"

    feature_names = tfidf_vectorizer.get_feature_names()
    important_indices = tfidf_test[0].nonzero()[1]
    important_scores = tfidf_test[0].data
    important_words = [(feature_names[i], round(score, 3)) for i, score in zip(important_indices, important_scores)]

    return label, sorted(important_words, key=lambda x: -abs(x[1]))[:10], round(confidence, 2)



#  working predict function

# def predict(url):
    
#     try:
#         article=Article(url)
#         article.download()
#         article.parse()
        
#         if len(article.text)<=500:
#             return[str(article.title)]+(["INVALID"]*3)

#         article.nlp()
        
#         # return [str(article.title), predict_fake(str(article.title),str(article.text)),str(article.summary),article.top_image]
#         label, top_words = predict_fake(str(article.title), str(article.text))
#         return [str(article.title), label, str(article.summary), article.top_image, top_words]

#     except ValueError:
#         return(["INVALID"]*4)
#     finally:
#         if len(article.text)<=500:
#             return[str(article.title)] + (["INVALID"]*4)
#         return  [str(article.title), predict_fake(str(article.title), str(article.text)),  str(article.summary),article.top_image] 

# def predict(url):
#     try:
#         article = Article(url)
#         article.download()
#         article.parse()

#         if len(article.text) <= 500:
#             return [str(article.title), "INVALID", "INVALID", "INVALID", []]

#         article.nlp()

#         label, top_words = predict_fake(str(article.title), str(article.text))
#         return [str(article.title), label, str(article.summary), article.top_image, top_words]

#     except Exception as e:
#         return ["INVALID", "INVALID", "INVALID", "INVALID", []]

def predict(url):
    try:
        article = Article(url)
        article.download()
        article.parse()

        if len(article.text) <= 100:
            return [str(article.title), "INVALID", "INVALID", "INVALID", [], 0, []]

        article.nlp()

        label, top_words, confidence = predict_fake(str(article.title), str(article.text))
        lime_words = explain_with_lime(article.text)  # new: lime explanation

        return [
            str(article.title),
            label,
            str(article.summary),
            article.top_image,
            top_words,
            confidence,
            lime_words
        ]

    except Exception:
        return ["INVALID", "INVALID", "INVALID", "INVALID", [], 0, []]



def get_headlines():
    final=[]
    top_headlines= newsapi.get_top_headlines(language='en')
    
    for i in top_headlines['articles']:
        k=predict(i['url'])
        final.append([
            i['url'],
            i['title'],
            i['description'],
            i['source']['name'],
            i['urlToImage'],
            k[1],          
            i['publishedAt'],
            k[4]        
        ])

        
    return final

# LIME
from lime.lime_text import LimeTextExplainer

class_names = ["FAKE", "REAL"]
explainer = LimeTextExplainer(class_names=class_names)

def explain_with_lime(text):
    # Predict probability wrapper for LIME
    def predict_proba(texts):
        tfidf = tfidf_vectorizer.transform(texts)
        return passiveaggressive_model.decision_function(tfidf)

    try:
        exp = explainer.explain_instance(
            text_instance=text,
            classifier_fn=lambda x: passiveaggressive_model.decision_function(tfidf_vectorizer.transform(x)),
            num_features=10
        )

        # Convert explanation to (word, weight) list
        lime_words = [(word, weight) for word, weight in exp.as_list()]
        return lime_words
    except Exception as e:
        print("LIME failed:", e)
        return []
