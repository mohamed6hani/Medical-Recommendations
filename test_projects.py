"""Quick checks. Run `python -m unittest`."""

import unittest

import chatbot
import treatment


class TreatmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.target = treatment.load()

    def test_everyone_is_kept_and_nothing_is_missing_except_impossible_ages(self):
        self.assertEqual(len(self.data), 1259)
        self.assertEqual(self.target.sum(), 637)
        self.assertEqual(self.data.drop(columns=["Age"]).isna().sum().sum(), 0)
        self.assertTrue(self.data["Age"].dropna().between(15, 100).all())

    def test_men_who_typed_m_are_not_counted_as_women(self):
        for text, group in {"M": "man", "male ": "man", "F": "woman", "Female": "woman", "enby": "other or unclear"}.items():
            self.assertEqual(treatment.group_gender(text), group)

    def test_free_text_comments_are_not_included(self):
        self.assertNotIn("comments", self.data.columns)

    def test_a_model_beats_guessing_without_the_giveaway_question(self):
        data = self.data.drop(columns=["work_interfere"])
        model = treatment.build(treatment.MODELS["Logistic regression"], data)
        score = treatment.cross_val_score(model, data, self.target, cv=5).mean()
        self.assertGreater(score, 0.65)


class ChatBotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = chatbot.ChatBot()

    def test_new_wording_reaches_the_right_topic(self):
        for message, topic in {
            "I haven't been sleeping well lately": "sleep",
            "my migraine is back": "headache",
            "I've got a runny nose and cough": "cold",
            "can I mix these pills?": "medicine",
        }.items():
            self.assertEqual(self.bot.topic(message), topic, message)

    def test_it_says_so_when_it_is_not_sure(self):
        for message in ("what is the capital of france", "play some music", "how much does a car cost", "asdf qwerty"):
            self.assertEqual(self.bot.reply(message), self.bot.replies["off_topic"], message)

    def test_emergencies_and_crisis_messages_never_reach_the_model(self):
        for message in ("I have chest pain", "I can’t breathe", "He passed out"):
            self.assertEqual(self.bot.reply(message), chatbot.URGENT_REPLY, message)
        for message in ("I want to die", "I feel suicidal", "I have a headache and no reason to live"):
            self.assertEqual(self.bot.reply(message), chatbot.CRISIS_REPLY, message)

    def test_it_never_gives_a_dose(self):
        self.assertIn("can't advise on medicines", self.bot.reply("what is the dose for this medicine"))

    def test_it_is_much_better_than_guessing(self):
        self.assertGreater(chatbot.measure(), 0.6)


if __name__ == "__main__":
    unittest.main()
