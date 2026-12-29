"""A small health chatbot. Run `python chatbot.py` and type `quit` to stop.

It works out what a message is about and gives one fixed, general reply. It does
not give medical advice.
"""

import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline, make_union

INTENTS = Path(__file__).with_name("intents.json")
SURE_ENOUGH = 0.3  # below this, say so instead of guessing (11 topics, so 0.09 is a pure guess)

# These are checked with plain rules before the model, because a mistake here matters most.
URGENT = re.compile(
    r"chest pain|chest hurts|can'?t breathe|cannot breathe|trouble breathing|hard to breathe|unconscious"
    r"|passed out|heavy bleeding|bleeding a lot|won'?t stop bleeding|stroke|heart attack|overdose|poison"
)
CRISIS = re.compile(
    r"suicid|kill (myself|me)|end my life|end it all|want to die|wanna die|don'?t want to (live|be alive|be here)"
    r"|better off dead|(hurt|harm|cut|cutting|hurting|harming) myself|self.?harm|no reason to live"
)
URGENT_REPLY = "This could be an emergency. Please call an ambulance now (123 in Egypt) or go to the nearest hospital."
CRISIS_REPLY = (
    "I'm really sorry you're going through this. You deserve help from a person, not a program. "
    "Please contact someone you trust or a doctor now, and tell them what you told me. "
    "If you are in danger right now, call your local emergency number (123 for an ambulance in Egypt)."
)


def load(path=INTENTS):
    """Return the example phrases, the topic of each, and the reply for each topic."""
    intents = json.loads(Path(path).read_text(encoding="utf-8"))
    phrases = [phrase for intent in intents.values() for phrase in intent["patterns"]]
    topics = [topic for topic, intent in intents.items() for _ in intent["patterns"]]
    return phrases, topics, {topic: intent["reply"] for topic, intent in intents.items()}


def build():
    """Count words and parts of words (so 'sleeping' is close to 'sleep'), then pick a topic."""
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    parts = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    return make_pipeline(make_union(words, parts), LogisticRegression(C=10, max_iter=1000))


class ChatBot:
    def __init__(self):
        phrases, topics, self.replies = load()
        self.model = build().fit(phrases, topics)

    def topic(self, message):
        """Return the topic of a message, or None if the model is not sure enough."""
        chances = self.model.predict_proba([message])[0]
        return self.model.classes_[chances.argmax()] if chances.max() >= SURE_ENOUGH else None

    def reply(self, message):
        text = message.lower().replace("’", "'")
        if CRISIS.search(text):
            return CRISIS_REPLY
        if URGENT.search(text):
            return URGENT_REPLY
        return self.replies[self.topic(message) or "off_topic"]


def measure():
    """Share of example phrases put in the right topic when they were left out of training."""
    phrases, topics, _ = load()
    folds = StratifiedKFold(n_splits=8, shuffle=True, random_state=0)
    guesses = cross_val_predict(build(), phrases, topics, cv=folds)
    return sum(guess == topic for guess, topic in zip(guesses, topics)) / len(topics)


if __name__ == "__main__":
    bot = ChatBot()
    print("Ask me about sleep, stress, colds, headaches or exercise. I can't give medical advice.")
    while (message := input("You: ").strip().lower()) not in {"quit", "exit"}:
        if message:
            print("Bot:", bot.reply(message))
