# Medical Recommendations

Two small health projects in Python and scikit-learn. I first built them as notebooks in 2024. In December 2026 I cleaned them up, fixed the mistakes I found and added tests.

These are learning projects. They do not diagnose anyone and do not replace a doctor.

## 1. Who seeks treatment? (`treatment.py`)

Predicts from survey answers whether a person has sought mental health treatment, using 1,259 answers from people working in tech.

| Model | Accuracy | With the giveaway question |
|---|---|---|
| Always the same answer | 50.6% | 50.6% |
| Logistic regression | 70.9% | 83.2% |
| Random forest | 71.7% | 82.8% |
| SVM | **72.2%** | 83.5% |

Average of 5 rounds of 5-fold cross-validation. The spread between folds is about 2 to 3 points, so the three models are equally good.

**The giveaway question** is "does your condition interfere with your work?". Of the 264 people who skipped it, 260 had never sought treatment, so it mostly tells the model who has a condition at all. The first column leaves it out, and that is the result I trust.

The strongest sign was family history: 74% of people with a family history had sought treatment, against 35% of the others.

### What was wrong in the 2024 version

- It dropped every row with a missing answer, which left 602 of 1,259 people, all in the United States. About 71% of them had sought treatment, so always answering "yes" already scored 71%, and the 82% it reported looked better than it was.
- People typed their gender in 49 ways. Only the exact word "male" counted as a man, so 92 men who typed "M" or similar were counted as women.
- Ages such as -1726 were kept. They are now treated as missing.

## 2. Health chatbot (`chatbot.py`)

Works out what a message is about and gives one fixed, general reply on sleep, stress, colds, headaches or exercise. It never suggests a medicine or a dose.

- Messages about an emergency or self-harm are caught by plain rules before the model sees them.
- If it is not sure, it says so.

On 18 new health messages it picked the right topic for 16 and said it was not sure for 2. It turned away 12 of 15 off-topic questions; for example, it took "can you book a flight" for a doctor's appointment. When its own example phrases are left out of training, it gets 64% right across 11 topics. More example phrases would help most.

The original phrase list was lost, so `intents.json` was written again in 2026. The rules only know the wordings listed in the code, and only in English, so this is not safe to use as a real service.

## Run it

```
pip install -r requirements.txt
python treatment.py
python chatbot.py
python -m unittest
```

## Data

`survey.csv` is the [2014 Mental Health in Tech Survey](https://figshare.com/articles/dataset/OSMI_Mental_Health_in_Tech_Survey/5579458) by Open Sourcing Mental Illness, shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). I removed the time and free-text comment columns.
