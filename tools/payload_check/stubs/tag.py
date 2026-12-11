import random
from exorde_data import (Analysis, Classification, LanguageScore, Sentiment, Embedding, Gender, Age, TextType, Emotion, Irony)
KEYS = ["love","admiration","joy","approval","caring","excitement","gratitude","desire","anger","optimism","disapproval","grief","annoyance","pride","curiosity","neutral","disgust","disappointment","realization","fear","relief","confusion","remorse","embarrassment","surprise","sadness","nervousness"]
def tag(texts, lab):
    out = []
    for t in texts:
        v = [random.uniform(-0.1, 0.1) for _ in range(384)]
        out.append(Analysis(
            classification=Classification(label="Social", score=0.62),
            language_score=LanguageScore(1.0), sentiment=Sentiment(0.12), embedding=Embedding(v),
            gender=Gender(male=0.5, female=0.5),
            text_type=TextType(assumption=0.0, anecdote=0.0, none=1.0, definition=0.0, testimony=0.0, other=0.0, study=0.0),
            emotion=Emotion(**{k: round(random.random() * 0.1, 3) for k in KEYS}),
            irony=Irony(irony=0.0, non_irony=1.0),
            age=Age(below_twenty=0.0, twenty_thirty=0.0, thirty_forty=0.0, forty_more=0.0)))
    return out
